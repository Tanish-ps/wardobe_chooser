import pandas as pd
import numpy as np

class Node:

    def __init__(self, feature=None, label=None):
        self.feature = feature
        self.label = label
        self.children = {}

def entropy(label):

    values, counts = np.unique(label, return_counts=True)
    total = len(label)
    ent = 0
    for count in counts:
        p = count / total
        ent -= p * np.log2(p)

    return ent

def ig(df, feature, parent_entropy):

    values = np.unique(df[feature])

    weighted_entropy = 0

    for v in values:

        subset = df[df[feature] == v]

        weight = len(subset) / len(df)

        weighted_entropy += weight * entropy(subset["label"])

    information_gain = parent_entropy - weighted_entropy

    return information_gain


def build_tree(df, features):

    labels = df["label"]


    if len(np.unique(labels)) == 1:
        return Node(label=labels.iloc[0])

    if len(features) == 0:
        return Node(label=labels.mode()[0])

    parent_entropy = entropy(labels)

    best_ig = -1
    best_feature = None

    for feature in features:

        information_gain = ig(df, feature, parent_entropy)

        if information_gain > best_ig:
            best_ig = information_gain
            best_feature = feature

    node = Node(feature=best_feature)

    values = np.unique(df[best_feature])

    for v in values:

        subset = df[df[best_feature] == v]

        remaining_features = [f for f in features if f != best_feature]

        child = build_tree(subset, remaining_features)

        node.children[v] = child

    return node


def predict(node, sample):

    if node.label is not None:
        return node.label

    feature = node.feature

    value = sample[feature]

    if value in node.children:
        return predict(node.children[value], sample)
    else:
        return "Unknown Combination"


df = pd.read_csv("outfit_dataset.csv")

features = df.columns.drop("label")


tree = build_tree(df, features)

correct = 0

for i in range(len(df)):

    sample = df.iloc[i]

    prediction = predict(tree, sample)

    actual = sample["label"]

    if prediction == actual:
        correct += 1

accuracy = correct / len(df)

print("Accuracy:", accuracy)

print("\nEnter Outfit Details")

shirt = input("Enter Shirt Color: ")
pant = input("Enter Pant Color: ")
occasion = input("Enter Occasion: ")

sample = {
    "shirt_color": shirt,
    "pant_color": pant,
    "occasion": occasion
}

result = predict(tree, sample)
if result == 1:
    print("Good outfit")
else:
    print("Bad outfit")