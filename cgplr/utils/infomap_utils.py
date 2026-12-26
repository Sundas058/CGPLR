import time

class TextColors:
    HEADER = '\x1b[35m'
    OKBLUE = '\x1b[34m'
    OKGREEN = '\x1b[32m'
    WARNING = '\x1b[33m'
    FATAL = '\x1b[31m'
    ENDC = '\x1b[0m'
    BOLD = '\x1b[1m'
    UNDERLINE = '\x1b[4m'

class Timer:

    def __init__(self, name='task', verbose=True):
        self.name = name
        self.verbose = verbose

    def __enter__(self):
        self.start = time.time()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.verbose:
            print('[Time] {} consumes {:.4f} s'.format(self.name, time.time() - self.start))
        return exc_type is None
