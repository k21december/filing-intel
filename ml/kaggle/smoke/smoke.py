# 1-minute CPU smoke kernel: proves `kaggle kernels push` + `output` work before any GPU run.
import json, platform, sys
json.dump({"ok": True, "python": sys.version.split()[0], "platform": platform.platform()}, open("smoke.json", "w"))
print("smoke ok")
