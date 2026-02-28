import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
import pandas as pd

# Carregar o dataset iris
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df["Species"] = iris.target_names[iris.target]

# Configurar a visualização
plt.figure(figsize=(8, 5))
sns.swarmplot(data=df, x="Species", y="petal length (cm)")
plt.title("Beeswarm Plot: Petal Length by Species")
plt.tight_layout()
plt.show()