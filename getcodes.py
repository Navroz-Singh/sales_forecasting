import os

def collect_python_codes(root_folder="."):
    output_file = os.path.join(root_folder, "all_codes.txt")
    
    with open(output_file, "w", encoding="utf-8") as outfile:
        for dirpath, _, filenames in os.walk(root_folder):
            for filename in filenames:
                if filename.endswith(".py") and filename != "getcodes.py" and filename != "demo_gen.py":
                    file_path = os.path.join(dirpath, filename)
                    relative_path = os.path.relpath(file_path, root_folder)
                    outfile.write(f"# File: .\{relative_path}\n")
                    with open(file_path, "r", encoding="utf-8") as infile:
                        outfile.write(infile.read())
                    outfile.write("\n" * 30)

    print(f"All Python codes have been concatenated into {output_file}")

if __name__ == "__main__":
    collect_python_codes(".")
