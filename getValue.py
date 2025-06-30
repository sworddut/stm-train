#找出同级下的所有output-*文件夹
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.listdir('.')
output_dirs = [d for d in os.listdir('.') if d.startswith('output-') and os.path.isdir(d)]

for i in output_dirs:
    txt_dir = os.path.join(i, 'DAVIS17')
    if os.path.exists(txt_dir):
        txt_files = [f for f in os.listdir(txt_dir) if f.endswith('.txt')]
        for txt_file in txt_files:
            file_path = os.path.join(txt_dir, txt_file)
            with open(file_path, 'r') as f:
                lines = f.readlines()
                # only print the last line of the file
                if lines:
                    last_line = lines[-1].strip()
                    print(f"{i}/{txt_file}: {last_line}")
                else:
                    print(f"{i}/{txt_file} is empty.")
    else:
        print(f"{i} does not contain a DAVIS17 directory.")
        continue
    print(f"Processed {i} successfully.")
print("All directories processed.")