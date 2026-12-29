"""仅更新编号讲义末尾的前后链接；不生成或改写讲义正文。"""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MARKER = "<!-- course-navigation -->"


def lessons():
    return sorted(ROOT.glob("[0-9][0-9]-*/[0-9][0-9].md"))


def footer(files, i):
    links = []
    if i:
        prev = files[i - 1]
        links.append(f"[← 第 {prev.stem} 讲](../{prev.relative_to(ROOT).as_posix()})")
    links.append("[课程目录](../README.md)")
    if i + 1 < len(files):
        nxt = files[i + 1]
        links.append(f"[第 {nxt.stem} 讲 →](../{nxt.relative_to(ROOT).as_posix()})")
    return MARKER + "\n\n---\n\n" + " · ".join(links) + "\n"


def main():
    files = lessons()
    for i, path in enumerate(files):
        original = path.read_text(encoding="utf-8")
        body = original.partition(MARKER)[0].rstrip()
        updated = body + "\n\n" + footer(files, i)
        if original != updated:
            path.write_text(updated, encoding="utf-8")
    print(f"已生成 {len(files)} 篇讲义的导航")


if __name__ == "__main__":
    main()
