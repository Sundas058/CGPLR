import random
from collections import defaultdict

class SharedBatchSampler:

    def __init__(self, labels, batch_size, instances, iterations, seed):
        self.labels = list(map(int, labels))
        self.batch_size, self.instances, self.iterations, self.seed = (batch_size, instances, iterations, seed)
        if batch_size < instances or iterations < 1 or (not self.labels):
            raise ValueError('invalid shared batch settings')

    def __len__(self):
        return self.iterations

    def __iter__(self):
        rng = random.Random(self.seed)
        groups = defaultdict(list)
        for i, label in enumerate(self.labels):
            if label >= 0:
                groups[label].append(i)
        ids = sorted(groups)
        n_hard = int(self.batch_size * 0.75) // self.instances * self.instances if ids else 0
        for step in range(self.iterations):
            count = n_hard // self.instances
            chosen = rng.sample(ids, count) if count <= len(ids) else rng.choices(ids, k=count)
            batch = [i for pid in chosen for i in rng.choices(groups[pid], k=self.instances)]
            batch.extend(rng.choices(range(len(self.labels)), k=self.batch_size - len(batch)))
            rng.shuffle(batch)
            yield [(index, self.seed * 1000003 + step * self.batch_size + slot) for slot, index in enumerate(batch)]
