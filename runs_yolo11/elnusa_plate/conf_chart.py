import os
import re
import matplotlib.pyplot as plt

# Ambil path file berdasarkan lokasi script
base_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(base_dir, "conf_thres.txt")

with open(file_path, "r") as f:
    lines = f.readlines()

conf_list = []
exact_acc = []
char_acc = []

current_conf = None

for line in lines:
    line = line.strip()

    # Ambil conf threshold
    if re.match(r"^\d+(\.\d+)?(\s*-\s*\d+(\.\d+)?)?$", line):
        if "-" in line:
            nums = re.findall(r"\d+\.\d+", line)
            current_conf = sum(map(float, nums)) / len(nums)
        else:
            current_conf = float(line)

    # Ambil Exact Acc
    elif "Exact Acc" in line:
        value = float(line.split(":")[1].strip())
        exact_acc.append(value)

    # Ambil Char Acc
    elif "Char Acc" in line:
        value = float(line.split(":")[1].strip())
        char_acc.append(value)
        conf_list.append(current_conf)

# Cek apakah data ada
if not conf_list:
    print("Data tidak terbaca. Cek format file conf_thres.txt")
    exit()

# Sorting berdasarkan conf
data = sorted(zip(conf_list, exact_acc, char_acc))
conf_list, exact_acc, char_acc = zip(*data)

# Plot
plt.figure()
plt.plot(conf_list, exact_acc, marker='o')
plt.plot(conf_list, char_acc, marker='o')

plt.xlabel("Confidence Threshold")
plt.ylabel("Accuracy")
plt.title("Performance vs Confidence Threshold")
plt.legend(["Exact Accuracy", "Char Accuracy"])
plt.grid(True)

plt.show()