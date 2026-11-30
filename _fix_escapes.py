import re

path = "generate_network_dashboard.py"
with open(path, "r", encoding="utf-8") as f:
    content = f.read()

# Fix 1: JS regex \s inside Python f-string needs \\s
content = content.replace(
    r"q.toLowerCase().split(/\s*[",
    r"q.toLowerCase().split(/\\s*["
)
content = content.replace(
    r"|\s+/)",
    r"|\\s+/)"
)

# Fix 2: Unicode print char that cp1252 can't encode
content = content.replace("\u2713", "OK")
content = content.replace("\u2192", "->")

with open(path, "w", encoding="utf-8") as f:
    f.write(content)

print("Fixes applied successfully.")
