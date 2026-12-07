from pathlib import Path
import re


def get_named_files(dir: str, filter: str, pattern: str):
    dir_path = Path(dir)
    files = sorted(dir_path.glob(filter))

    if not files:
        print(f"No {filter} files found in {dir_path.resolve()}")
        return None

    # check all the files have the expected format
    regex = re.compile(pattern)
    unmatched_files = [file.name for file in files if not regex.match(file.name)]
    if len(unmatched_files) > 0:
        print(f"Found {len(unmatched_files)} unmatching config file names: {unmatched_files}")

    print(f"Found {len(files)} files.")
    return files if len(files) > 0 else None
