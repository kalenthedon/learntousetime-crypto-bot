from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

import requests

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))


NOTION_ENV_PATH = Path("deployment/notion.env")
NOTION_API_TOKEN_ENV = "NOTION_API_TOKEN"
NOTION_PARENT_PAGE_ID_ENV = "NOTION_PARENT_PAGE_ID"
NOTION_API_VERSION_ENV = "NOTION_API_VERSION"
DEFAULT_NOTION_API_VERSION = "2026-03-11"
DEFAULT_STRUCTURE_PATH = Path("ops/notion/course_structure.json")
DEFAULT_COURSE_MAP_PATH = Path("ops/notion/course_map.json")
DEFAULT_LESSON_PAGES_PATH = Path("ops/notion/lesson_pages_foundations.json")
DEFAULT_LESSON_FINISHERS_PATH = Path("ops/notion/lesson_page_finishers.json")


def load_local_env_file(path: Path = NOTION_ENV_PATH) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ.setdefault(key, value)


def require_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def normalize_notion_id(value: str) -> str:
    raw = value.strip().replace("-", "")
    if len(raw) != 32:
        return value.strip()
    return f"{raw[:8]}-{raw[8:12]}-{raw[12:16]}-{raw[16:20]}-{raw[20:]}"


class NotionClient:
    def __init__(self, token: str, api_version: str = DEFAULT_NOTION_API_VERSION):
        self.base_url = "https://api.notion.com/v1"
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {token}",
                "Notion-Version": api_version,
                "Content-Type": "application/json",
            }
        )

    def _request(self, method: str, path: str, payload: dict | None = None) -> dict:
        response = self.session.request(method=method, url=f"{self.base_url}{path}", json=payload, timeout=30)
        if response.status_code >= 400:
            detail = response.text.strip()
            raise RuntimeError(f"Notion API {method} {path} failed: {response.status_code} {detail}")
        return response.json()

    def me(self) -> dict:
        return self._request("GET", "/users/me")

    def retrieve_page(self, page_id: str) -> dict:
        return self._request("GET", f"/pages/{normalize_notion_id(page_id)}")

    def list_block_children(self, block_id: str) -> list[dict]:
        children: list[dict] = []
        cursor: str | None = None
        while True:
            path = f"/blocks/{normalize_notion_id(block_id)}/children?page_size=100"
            if cursor:
                path += f"&start_cursor={cursor}"
            data = self._request("GET", path)
            children.extend(data.get("results", []))
            if not data.get("has_more"):
                break
            cursor = data.get("next_cursor")
        return children

    def create_child_page(self, parent_page_id: str, title: str, children: list[dict], emoji: str | None = None) -> dict:
        payload: dict[str, Any] = {
            "parent": {"type": "page_id", "page_id": normalize_notion_id(parent_page_id)},
            "properties": {
                "title": {
                    "title": [
                        {
                            "type": "text",
                            "text": {"content": title},
                        }
                    ]
                }
            },
            "children": children,
        }
        if emoji:
            payload["icon"] = {"type": "emoji", "emoji": emoji}
        return self._request("POST", "/pages", payload)

    def update_page(self, page_id: str, payload: dict) -> dict:
        return self._request("PATCH", f"/pages/{normalize_notion_id(page_id)}", payload)

    def append_block_children(self, block_id: str, children: list[dict]) -> dict:
        return self._request("PATCH", f"/blocks/{normalize_notion_id(block_id)}/children", {"children": children})


def build_heading_block(text: str, level: int = 2) -> dict:
    block_type = f"heading_{level}"
    return {
        "object": "block",
        "type": block_type,
        block_type: {
            "rich_text": [{"type": "text", "text": {"content": text}}],
        },
    }


def build_paragraph_block(text: str) -> dict:
    return {
        "object": "block",
        "type": "paragraph",
        "paragraph": {
            "rich_text": [{"type": "text", "text": {"content": text}}],
        },
    }


def build_bullet_block(text: str) -> dict:
    return {
        "object": "block",
        "type": "bulleted_list_item",
        "bulleted_list_item": {
            "rich_text": [{"type": "text", "text": {"content": text}}],
        },
    }


def build_numbered_block(text: str) -> dict:
    return {
        "object": "block",
        "type": "numbered_list_item",
        "numbered_list_item": {
            "rich_text": [{"type": "text", "text": {"content": text}}],
        },
    }


def page_title_from_page(page: dict) -> str:
    title_prop = ((page.get("properties") or {}).get("title") or {}).get("title") or []
    return "".join(chunk.get("plain_text", "") for chunk in title_prop).strip()


def child_page_title_from_block(block: dict) -> str:
    if block.get("type") != "child_page":
        return ""
    return str((block.get("child_page") or {}).get("title", "")).strip()


def plain_text_from_block(block: dict) -> str:
    block_type = block.get("type")
    if not block_type:
        return ""
    payload = block.get(block_type) or {}
    rich = payload.get("rich_text") or []
    if rich:
        return "".join(part.get("plain_text", "") for part in rich).strip()
    if block_type == "child_page":
        return str((block.get("child_page") or {}).get("title", "")).strip()
    return ""


def existing_child_pages(client: NotionClient, parent_page_id: str) -> dict[str, str]:
    pages: dict[str, str] = {}
    for block in client.list_block_children(parent_page_id):
        title = child_page_title_from_block(block)
        if title:
            pages[title] = block.get("id")
    return pages


def build_page_children(page_spec: dict) -> list[dict]:
    blocks = [
        build_paragraph_block(page_spec["summary"]),
        build_heading_block("What Students Will Learn", level=2),
    ]
    blocks.extend(build_bullet_block(section) for section in page_spec.get("sections", []))
    blocks.append(build_heading_block("Instructor Notes", level=2))
    blocks.append(
        build_paragraph_block(
            "Use this section to adapt the lesson to your delivery style, examples, and student level."
        )
    )
    return blocks


def build_course_map_children(course_map: dict) -> list[dict]:
    blocks = [build_paragraph_block(course_map["summary"])]
    blocks.append(build_heading_block("Primary Student Journey", level=2))
    blocks.extend(build_numbered_block(item) for item in course_map.get("student_path", []))
    blocks.append(build_heading_block("Where Existing Pages Best Fit", level=2))
    for item in course_map.get("reference_mappings", []):
        blocks.append(
            build_bullet_block(f"{item['existing_page']} -> {item['target']}. {item['notes']}")
        )
    blocks.append(build_heading_block("Keep Standalone", level=2))
    blocks.extend(build_bullet_block(item) for item in course_map.get("keep_standalone", []))
    blocks.append(build_heading_block("Recommended Build Order", level=2))
    blocks.extend(build_numbered_block(item) for item in course_map.get("next_build_order", []))
    return blocks


def build_section_blocks(section: dict) -> list[dict]:
    blocks = [build_heading_block(section["heading"], level=2)]
    blocks.extend(build_paragraph_block(text) for text in section.get("paragraphs", []))
    blocks.extend(build_bullet_block(text) for text in section.get("bullets", []))
    blocks.extend(build_numbered_block(text) for text in section.get("numbered", []))
    return blocks


def build_lesson_page_children(page_spec: dict) -> list[dict]:
    blocks: list[dict] = []
    for section in page_spec.get("sections", []):
        blocks.extend(build_section_blocks(section))
    return blocks


def build_finishers_children(page_spec: dict) -> list[dict]:
    blocks: list[dict] = []
    for section in page_spec.get("sections", []):
        blocks.extend(build_section_blocks(section))
    return blocks


def load_structure(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def notion_config() -> dict:
    load_local_env_file()
    return {
        "token": require_env(NOTION_API_TOKEN_ENV),
        "parent_page_id": normalize_notion_id(require_env(NOTION_PARENT_PAGE_ID_ENV)),
        "api_version": os.getenv(NOTION_API_VERSION_ENV, DEFAULT_NOTION_API_VERSION).strip() or DEFAULT_NOTION_API_VERSION,
    }


def check_access() -> dict:
    config = notion_config()
    client = NotionClient(token=config["token"], api_version=config["api_version"])
    me = client.me()
    parent = client.retrieve_page(config["parent_page_id"])
    child_pages = existing_child_pages(client, config["parent_page_id"])
    return {
        "ok": True,
        "bot_name": me.get("name"),
        "parent_page_id": config["parent_page_id"],
        "parent_page_title": page_title_from_page(parent),
        "existing_child_page_count": len(child_pages),
        "existing_child_pages": sorted(child_pages),
        "api_version": config["api_version"],
    }


def bootstrap_structure(structure_path: Path, dry_run: bool = False) -> dict:
    config = notion_config()
    client = NotionClient(token=config["token"], api_version=config["api_version"])
    structure = load_structure(structure_path)
    parent = client.retrieve_page(config["parent_page_id"])
    existing = existing_child_pages(client, config["parent_page_id"])
    created: list[str] = []
    skipped: list[str] = []
    for page_spec in structure.get("pages", []):
        title = str(page_spec["title"]).strip()
        if title in existing:
            skipped.append(title)
            continue
        if dry_run:
            created.append(title)
            continue
        client.create_child_page(
            parent_page_id=config["parent_page_id"],
            title=title,
            children=build_page_children(page_spec),
            emoji=page_spec.get("emoji"),
        )
        created.append(title)
    return {
        "ok": True,
        "dry_run": dry_run,
        "workspace_name": structure.get("workspace_name"),
        "parent_page_id": config["parent_page_id"],
        "parent_page_title": page_title_from_page(parent),
        "created_count": len(created),
        "skipped_count": len(skipped),
        "created_pages": created,
        "skipped_pages": skipped,
    }


def create_course_map(course_map_path: Path, dry_run: bool = False) -> dict:
    config = notion_config()
    client = NotionClient(token=config["token"], api_version=config["api_version"])
    parent = client.retrieve_page(config["parent_page_id"])
    existing = existing_child_pages(client, config["parent_page_id"])
    course_map = load_structure(course_map_path)
    title = str(course_map["title"]).strip()
    if title in existing:
        return {
            "ok": True,
            "dry_run": dry_run,
            "parent_page_id": config["parent_page_id"],
            "parent_page_title": page_title_from_page(parent),
            "created": False,
            "skipped_reason": "page_already_exists",
            "page_title": title,
        }
    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "parent_page_id": config["parent_page_id"],
            "parent_page_title": page_title_from_page(parent),
            "created": True,
            "page_title": title,
        }
    page = client.create_child_page(
        parent_page_id=config["parent_page_id"],
        title=title,
        children=build_course_map_children(course_map),
        emoji=course_map.get("emoji"),
    )
    return {
        "ok": True,
        "dry_run": False,
        "parent_page_id": config["parent_page_id"],
        "parent_page_title": page_title_from_page(parent),
        "created": True,
        "page_title": title,
        "page_id": page.get("id"),
    }


def replace_page_children(client: NotionClient, page_id: str, new_children: list[dict]) -> dict:
    existing_children = client.list_block_children(page_id)
    client.update_page(page_id, {"erase_content": True})
    appended = 0
    for idx in range(0, len(new_children), 100):
        chunk = new_children[idx : idx + 100]
        client.append_block_children(page_id, chunk)
        appended += len(chunk)
    return {"erased_count": len(existing_children), "appended_count": appended}


def hydrate_lesson_pages(lesson_pages_path: Path, dry_run: bool = False) -> dict:
    config = notion_config()
    client = NotionClient(token=config["token"], api_version=config["api_version"])
    parent = client.retrieve_page(config["parent_page_id"])
    existing = existing_child_pages(client, config["parent_page_id"])
    payload = load_structure(lesson_pages_path)
    updated: list[dict] = []
    missing: list[str] = []
    for page_spec in payload.get("pages", []):
        title = str(page_spec["title"]).strip()
        page_id = existing.get(title)
        if not page_id:
            missing.append(title)
            continue
        new_children = build_lesson_page_children(page_spec)
        if dry_run:
            updated.append({"title": title, "page_id": page_id, "block_count": len(new_children), "dry_run": True})
            continue
        result = replace_page_children(client, page_id, new_children)
        updated.append({"title": title, "page_id": page_id, **result})
    return {
        "ok": True,
        "dry_run": dry_run,
        "parent_page_id": config["parent_page_id"],
        "parent_page_title": page_title_from_page(parent),
        "updated_pages": updated,
        "missing_pages": missing,
    }


def append_finishers(lesson_finishers_path: Path, dry_run: bool = False) -> dict:
    config = notion_config()
    client = NotionClient(token=config["token"], api_version=config["api_version"])
    parent = client.retrieve_page(config["parent_page_id"])
    existing = existing_child_pages(client, config["parent_page_id"])
    payload = load_structure(lesson_finishers_path)
    updated: list[dict] = []
    missing: list[str] = []
    for page_spec in payload.get("pages", []):
        title = str(page_spec["title"]).strip()
        page_id = existing.get(title)
        if not page_id:
            missing.append(title)
            continue
        current_blocks = client.list_block_children(page_id)
        existing_headings = {
            plain_text_from_block(block)
            for block in current_blocks
            if block.get("type") in {"heading_1", "heading_2", "heading_3", "heading_4"}
        }
        sections_to_add = [
            section for section in page_spec.get("sections", []) if str(section.get("heading", "")).strip() not in existing_headings
        ]
        new_children = []
        for section in sections_to_add:
            new_children.extend(build_section_blocks(section))
        if dry_run:
            updated.append(
                {
                    "title": title,
                    "page_id": page_id,
                    "sections_to_add": [section.get("heading") for section in sections_to_add],
                    "block_count": len(new_children),
                    "dry_run": True,
                }
            )
            continue
        if new_children:
            for idx in range(0, len(new_children), 100):
                chunk = new_children[idx : idx + 100]
                client.append_block_children(page_id, chunk)
        updated.append(
            {
                "title": title,
                "page_id": page_id,
                "sections_added": [section.get("heading") for section in sections_to_add],
                "appended_count": len(new_children),
            }
        )
    return {
        "ok": True,
        "dry_run": dry_run,
        "parent_page_id": config["parent_page_id"],
        "parent_page_title": page_title_from_page(parent),
        "updated_pages": updated,
        "missing_pages": missing,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Connect and bootstrap Notion pages for Learn To Use Time.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("check", help="Verify token, page access, and child-page visibility.")

    bootstrap_parser = subparsers.add_parser("bootstrap", help="Create the saved course structure under the parent page.")
    bootstrap_parser.add_argument("--dry-run", action="store_true")
    bootstrap_parser.add_argument("--structure-path", default=str(DEFAULT_STRUCTURE_PATH))

    course_map_parser = subparsers.add_parser("course-map", help="Create a clean course map page under the parent page.")
    course_map_parser.add_argument("--dry-run", action="store_true")
    course_map_parser.add_argument("--course-map-path", default=str(DEFAULT_COURSE_MAP_PATH))

    lesson_pages_parser = subparsers.add_parser(
        "lesson-pages", help="Replace selected lesson pages with saved student-ready content."
    )
    lesson_pages_parser.add_argument("--dry-run", action="store_true")
    lesson_pages_parser.add_argument("--lesson-pages-path", default=str(DEFAULT_LESSON_PAGES_PATH))

    lesson_finishers_parser = subparsers.add_parser(
        "lesson-finishers", help="Append consistent next-step and review sections to selected pages."
    )
    lesson_finishers_parser.add_argument("--dry-run", action="store_true")
    lesson_finishers_parser.add_argument("--lesson-finishers-path", default=str(DEFAULT_LESSON_FINISHERS_PATH))

    args = parser.parse_args()

    if args.command == "check":
        result = check_access()
    elif args.command == "bootstrap":
        result = bootstrap_structure(Path(args.structure_path), dry_run=bool(args.dry_run))
    elif args.command == "course-map":
        result = create_course_map(Path(args.course_map_path), dry_run=bool(args.dry_run))
    elif args.command == "lesson-pages":
        result = hydrate_lesson_pages(Path(args.lesson_pages_path), dry_run=bool(args.dry_run))
    elif args.command == "lesson-finishers":
        result = append_finishers(Path(args.lesson_finishers_path), dry_run=bool(args.dry_run))
    else:
        raise RuntimeError(f"Unsupported command: {args.command}")
    print(json.dumps(result, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
