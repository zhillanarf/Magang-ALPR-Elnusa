import os

ROOT_DIR = "."
MAX_FILES = 20

def print_tree(path, prefix=""):
    try:
        entries = sorted(os.listdir(path))
    except PermissionError:
        return

    # pisahkan folder dan file
    dirs = [e for e in entries if os.path.isdir(os.path.join(path, e))]
    files = [e for e in entries if os.path.isfile(os.path.join(path, e))]

    # tampilkan semua folder
    for idx, d in enumerate(dirs):
        is_last_dir = (idx == len(dirs) - 1) and not files
        connector = "└── " if is_last_dir else "├── "
        print(prefix + connector + d)

        extension = "    " if is_last_dir else "│   "
        print_tree(os.path.join(path, d), prefix + extension)

    # tampilkan file (dibatasi)
    shown_files = files[:MAX_FILES]
    for i, f in enumerate(shown_files):
        is_last_file = i == len(shown_files) - 1
        connector = "└── " if is_last_file else "├── "
        print(prefix + connector + f)

    # info file tersembunyi
    if len(files) > MAX_FILES:
        print(prefix + f"└── ... ({len(files) - MAX_FILES} file lainnya)")

print_tree(ROOT_DIR)
