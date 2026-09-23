documents = [
    [1, 2],
    [8, 9],
    [2, 1]
]

query = [1, 1]
distances = []

for index, doc in enumerate(documents):

    distance = ((doc[0] - query[0]) ** 2 +
                (doc[1] - query[1]) ** 2) ** 0.5

    distances.append(distance)

    print("Index:", index)
    print("Document:", doc)
    print("Distance:", distance)
    print("--------------------")