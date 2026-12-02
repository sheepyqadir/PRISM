import numpy as np

DECIMALS = 2


class AttributeGenerator:
    def __init__(self, name):
        self.name = name

    def random_value(self):
        pass

    def __str__(self):
        return self.__class__.__name__[:-9]

    @property
    def json(self):
        return {"type": str(self), "parameters": dict(vars(self))}


class CategoricalAttributeGenerator(AttributeGenerator):
    def __init__(self, name, values=10, domain=None, min_group=1, max_group=None):
        super().__init__(name=name)

        if isinstance(values, int):
            values = list(range(1, values + 1))
        elif not isinstance(values, list):
            raise TypeError("Incompatible values type, must be list.")

        self.values = sorted(values)
        self.domain = self.values if domain is None else sorted(domain)

        if max_group is None or max_group > len(self.domain):
            self.max_group = len(self.domain)
        else:
            self.max_group = max_group

        self.min_group = max(min_group, 1)
        if self.min_group >= self.max_group:
            self.min_group = self.max_group - 1

    def random_value(self):
        return str(np.random.choice(self.values))

    def incorrect_value(self):
        values = [x for x in self.domain if x not in self.values]
        if not values:
            raise AttributeError("No incorrect values possible.")
        return str(np.random.choice(values))
