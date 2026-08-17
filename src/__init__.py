"""Sentiment analysis package for the e-commerce review project."""

import sys

# Hook for Numpy 1.x / 2.x pickle compatibility
try:
    import numpy._core
except ModuleNotFoundError:
    try:
        import numpy.core as _core
        sys.modules['numpy._core'] = _core
        
        # Populate all submodules of numpy.core into sys.modules as numpy._core.<name>
        for name in dir(_core):
            attr = getattr(_core, name)
            if isinstance(attr, type(sys)):
                sys.modules[f'numpy._core.{name}'] = attr
                
        # Explicitly map key submodules to be absolutely safe
        try:
            import numpy.core.numeric as num
            sys.modules['numpy._core.numeric'] = num
        except ImportError:
            pass
        try:
            import numpy.core.multiarray as mul
            sys.modules['numpy._core.multiarray'] = mul
        except ImportError:
            pass
    except ImportError:
        pass
