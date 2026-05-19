import matplotlib.pyplot as plt

# Data jumlah karakter
data = {
    "0": 427,
    "1": 1113,
    "2": 907,
    "3": 535,
    "4": 570,
    "5": 480,
    "6": 511,
    "7": 470,
    "8": 468,
    "9": 434,
    "A": 207,
    "B": 1574,
    "C": 110,
    "D": 186,
    "E": 163,
    "F": 256,
    "G": 86,
    "H": 106,
    "I": 165,
    "J": 141,
    "K": 298,
    "L": 108,
    "M": 88,
    "N": 127,
    "O": 162,
    "P": 178,
    "Q": 67,
    "R": 198,
    "S": 415,
    "T": 262,
    "U": 230,
    "V": 91,
    "W": 174,
    "X": 48,
    "Y": 127,
    "Z": 234,
}

# Urutkan dari yang terbanyak
sorted_data = dict(sorted(data.items(), key=lambda item: item[1], reverse=True))

# Pisahkan label dan jumlah
labels = list(sorted_data.keys())
counts = list(sorted_data.values())

# Plot bar chart
plt.figure()
plt.bar(labels, counts)

plt.xlabel("Karakter")
plt.ylabel("Jumlah")
plt.title("Distribusi Jumlah Karakter Label")
plt.xticks()

plt.tight_layout()
plt.show()