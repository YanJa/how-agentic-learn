"""2.3 节：行程读写工具——只允许操作本次运行目录里的 itinerary.md。

核心概念（文档 2.3.1）：
  1. 内容版本 = 文件正文的 SHA-256 哈希。内容变了，版本就变；没变，版本不变。
  2. 版本检查 + 写入必须在同一把锁里完成，防止并发插入导致「检查通过但文件已被别人改过」。
  3. 写入用「临时文件 + 原子替换」，避免写一半中断留下残缺文件。
  4. 模型不需要知道本机完整路径，只需传文件名；工具内部绑定本次运行目录。
"""
import hashlib
import os
from pathlib import Path
import tempfile
from threading import Lock

from registry import object_schema, TEXT


def register_plan_tools(registry, output):
    """把 read_plan / save_plan 两个工具登记到 registry 里。

    output 是本次运行的目录（由 run.py 创建），在这里绑定，
    模型就无需也无法指定完整路径——这是安全保障。
    """
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    lock = Lock()  # 只保护当前进程内的并发调用（跨进程需要文件锁/数据库事务）

    def path_for(name):
        """安全检查：只允许 itinerary.md，且不能是符号链接。"""
        if name != "itinerary.md":
            raise ValueError("本次仅操作 itinerary.md")
        path = output / name
        if path.is_symlink():
            raise ValueError("不能操作符号链接")
        return path

    def snapshot(path):
        """读取文件的当前状态：是否存在、内容版本（哈希）、正文。"""
        if not path.exists():
            # 文件不存在时版本为 missing，供首次写入使用。
            return {"ok": True, "exists": False, "version": "missing", "text": ""}
        content = path.read_bytes()
        return {
            "ok": True,
            "exists": True,
            # 用内容哈希当版本：同样内容得到同样版本，内容一变旧版本就失效。
            # 注意它反映的是「内容是否变化」，不是「修改次数」。
            "version": hashlib.sha256(content).hexdigest(),
            "text": content.decode("utf-8"),
        }

    def read_plan(name):
        with lock:  # 读也要加锁，保证读到的是完整一致的快照
            return snapshot(path_for(name))

    def save_plan(name, text, expected_version):
        path = path_for(name)
        with lock:
            # 关键：版本核对和写入必须在同一把锁里，否则两步之间可能被别的保存插入。
            current = snapshot(path)
            if current["version"] != expected_version:
                # 版本冲突：模型依据的是旧内容，拒绝写入，让它重新读取后再改。
                return {"ok": False, "error": "version_conflict",
                        "message": "行程已变化，请重新读取后修改。"}

            # 原子写入：先写临时文件，再 os.replace 整体替换目标。
            # 这样即使中途断电，目标文件要么是旧内容要么是新内容，不会是半个文件。
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(dir=output, delete=False) as stream:
                    temporary = Path(stream.name)
                    stream.write(text.encode("utf-8"))
                os.replace(temporary, path)  # 原子操作
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)  # 清理（replace 后已不存在，安全）

            # 返回写入后的新版本，模型可以据此确认保存成功。
            return {"ok": True, "name": name, "version": snapshot(path)["version"]}

    # 参数 schema：name 只能是 itinerary.md（用 enum 限制，比 object_schema 更严格）。
    name_schema = {"type": "string", "enum": ["itinerary.md"]}
    registry.add("read_plan", "读取本次行程及内容版本；不存在时版本为 missing。",
                 object_schema(name=name_schema), read_plan)
    registry.add("save_plan", "保存本次行程。先读取版本，再传 expected_version；新建传 missing。",
                 object_schema(name=name_schema, text=TEXT, expected_version=TEXT), save_plan)
