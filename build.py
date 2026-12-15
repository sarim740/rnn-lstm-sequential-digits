from pathlib import Path
Path("index.html").write_text(Path("template.html").read_text(encoding="utf8").replace("__DATA__",Path("results.json").read_text()),encoding="utf8")
