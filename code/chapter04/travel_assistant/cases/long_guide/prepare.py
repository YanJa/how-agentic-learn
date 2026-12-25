"""校验随包的长文快照；--refresh 从维基导游更新正文并保留署名与版本。"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parent
PAGES = {"hangzhou.md": "杭州", "suzhou.md": "苏州"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    manifest = ROOT / "sources.json"
    if args.refresh:
        records = []
        for name, title in PAGES.items():
            params = {"action": "query", "prop": "extracts|info", "explaintext": "1",
                      "exsectionformat": "wiki", "titles": title, "inprop": "url", "format": "json"}
            url = "https://zh.wikivoyage.org/w/api.php?" + urllib.parse.urlencode(params)
            request = urllib.request.Request(url, headers={"User-Agent": "HowAgenticTeaching/1.0"})
            with urllib.request.urlopen(request, timeout=45) as response:
                page = next(iter(json.load(response)["query"]["pages"].values()))
            revision = page["lastrevid"]
            fixed = f"https://zh.wikivoyage.org/w/index.php?oldid={revision}"
            history = page["fullurl"] + "?action=history"
            text = (f"# {title}旅行指南 · 维基导游正文快照\n\n"
                    f"作者：维基导游{title}条目贡献者。来源：{fixed}\n"
                    f"许可：CC BY-SA 4.0，https://creativecommons.org/licenses/by-sa/4.0/\n"
                    "这是社区旅行指南的固定快照，段落可能保留较早年份的信息，不代表实时运营情况。\n"
                    "处理：通过 MediaWiki 提取纯文本，保留章节与正文，移除图片、网页导航和链接格式；另加此说明。\n\n"
                    + page["extract"] + "\n")
            (ROOT / "knowledge" / name).write_text(text, encoding="utf-8")
            records.append({"file": name, "title": title, "revision": revision, "url": fixed,
                            "authors": history, "license": "CC-BY-SA-4.0", "characters": len(text),
                            "sha256": hashlib.sha256(text.encode()).hexdigest()})
        manifest.write_text(json.dumps({"downloaded_at": datetime.now(timezone.utc).isoformat(),
                                       "documents": records}, ensure_ascii=False, indent=2), encoding="utf-8")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    for record in data["documents"]:
        text = (ROOT / "knowledge" / record["file"]).read_text(encoding="utf-8")
        if hashlib.sha256(text.encode()).hexdigest() != record["sha256"]:
            raise SystemExit("资料已改变：" + record["file"] + "；请明确更新来源清单后再验收。")
        print(f"{record['file']}：{len(text):,} 字符，版本 {record['revision']}，校验通过。")


if __name__ == "__main__":
    main()
