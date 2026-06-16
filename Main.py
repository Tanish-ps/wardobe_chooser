import pandas as pd 
import numpy as np


def entropy(label):

    values,counts = np.unique(label,return_counts= True)
    total = len(label)
    ent = 0
    for count in counts:
        p = count/total
        ent -= p * np.log2(p)
    return ent

def ig(df,feature,parent_entropy):

    values = np.unique(df[feature])
    weighted_entropy = 0
    for v in values:
        subset = df[df[feature] == v]
        weight = len(subset)/len(df)
        weighted_entropy+= weight * entropy(subset["label"])

    information_gain = parent_entropy - weighted_entropy
    return information_gain
    

df = pd.read_csv("outfit_dataset.csv")

tot_entropy = entropy(df["label"])
# print(tot_entropy)
best_ig = -1
best_feature = None
for c in df.columns[:-1]:
    information_gain = ig(df,c,tot_entropy)
    if information_gain > best_ig:
        best_ig = information_gain
        best_feature = c
print(best_feature,best_ig)






