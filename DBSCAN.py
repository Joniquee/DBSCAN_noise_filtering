import numpy as np
import queue


class Node:
    def __init__(self, index, data):
        self.id = index
        self.label = None #  0 - importnant, 1 - border, 2 - noise
        self.closest = []
        self.visited = False
        self.cluster = None
        self.data = data

class DBSCAN:
    def __init__(self):
        pass

    def fit(self, X, eps, min_samples):#выборка в которой нужно убрать шумы
        self.eps = eps
        self.min_samples = min_samples 
        self.clusters_amount = 0  # далее - 1 -первый кластер, 2 - второй кластер и т.д. 0 - нет кластеров
        rows = X.shape[0]
        nodes = []
        nodes_q = queue.Queue()
        for i in range(rows):
            node = Node(i, X[i, :])
            nodes.append(node)
            for j in range(rows):
                if i == j:
                    continue
                distance = np.linalg.norm(X[i, :] - X[j, :])
                if distance <= self.eps:
                    node.closest.append(j)


        for i in range(rows):
            if nodes[i].visited:
                continue
            nodes_q.put((nodes[i], None))  # cluster_id пока неизвестен
            
            while nodes_q.qsize() > 0:
                node, inherited_cluster = nodes_q.get()
                
                if node.visited:
                    continue
                    
                node.visited = True
                
                if len(node.closest) >= self.min_samples:
                    node.label = 0  # core
                    if node.cluster is None:
                        if inherited_cluster is not None:
                            node.cluster = inherited_cluster
                        else:
                            self.clusters_amount += 1
                            node.cluster = self.clusters_amount
                
                current_cluster = node.cluster  # передаём дальше соседям
                nodes[node.id] = node
                
                for j in node.closest:
                    neighbor = nodes[j]
                    if neighbor.visited:
                        continue
                    nodes_q.put((neighbor, current_cluster))  # передаём cluster_id
                    nodes[j] = neighbor
        for node in nodes:
                    if node.label is not None:
                        continue
                    if any(nodes[j].label == 0 for j in node.closest):
                        node.label = 1  # border — сосед core-точки, все метки уже известны
                    else:
                        node.label = 2  # noise


        return [nodes[i] for i in range(rows) if nodes[i].label != 2]