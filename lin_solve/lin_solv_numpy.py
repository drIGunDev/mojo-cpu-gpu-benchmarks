import numpy as np
from data_provider import DataProvider

class Timer:
    def __init__(self):
        self.start_time = None

    def start(self):
        import datetime
        self.start_time = datetime.datetime.now()

    def duration(self):
        import datetime
        return (datetime.datetime.now() - self.start_time).total_seconds() * 1000

    def reset(self):
        self.start_time = None

if __name__ == '__main__':
    
    n = 5000
    data = DataProvider(n=n)

    A = data.init_A()
    X = data.init_X()
    B = DataProvider.init_B(A, X)

    DataProvider.pretty_print("A", A)
    DataProvider.pretty_print("X", X)
    DataProvider.pretty_print("B", B)

    t = Timer()

    print("start solving ...")
    t.start()
    XX = np.linalg.solve(A, B)
    print(f"n={n}")
    print(f"duration - {t.duration(): 0.0f} ms.")
    DataProvider.pretty_print("solved X", XX)
