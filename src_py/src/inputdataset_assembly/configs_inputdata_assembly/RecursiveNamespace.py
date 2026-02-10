class RecursiveNamespace:
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            if isinstance(value, dict):
                setattr(self, key, RecursiveNamespace(**value))
            else:
                setattr(self, key, value)