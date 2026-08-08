import re, hashlib
from pathlib import Path
from typing import List, Dict
from .config import RAW_TXT_DIR

_cache: List[Dict] = []


def load_logs() -> List[Dict]:
    if _cache:
        return _cache

    files = sorted(Path(RAW_TXT_DIR).glob("20*.txt"))
    messages = []
    for fp in files:
        date = fp.stem
        with fp.open(encoding="utf-8") as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                msg_id = hashlib.md5(f"{date}:{i}:{line}".encode()).hexdigest()[:12]
                m = re.match(r"\[(.+?)\]\s*:\s*(.+)", line)
                sender, content = m.groups() if m else ("Unknown", line)
                messages.append(
                    {"id": msg_id, "date": date, "sender": sender, "text": content}
                )
    _cache.extend(messages)
    return _cache
