import matplotlib.pyplot as plt

# 파일 경로 설정
file1 = '../result/tire/sparse_unbiased/losses.txt'
file2 = '../result/tire/sparse_inv_var_1_9/losses.txt'

def read_first_column(path):
    values = []
    with open(path, 'r') as f:
        for line in f:
            if line.strip():
                try:
                    val = float(line.strip().split()[0])
                    values.append(val)
                except:
                    continue
    return values

data1 = read_first_column(file1)
data2 = read_first_column(file2)

plt.figure(figsize=(10, 5))
plt.plot(data1, label='unbiased.txt', color='blue')
plt.plot(data2, label='holefilling.txt', color='orange')
plt.xlabel('Iteration')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('/mitsuba/result/tire/sparse.png')  # 그래프를 이미지로 저장
plt.show()