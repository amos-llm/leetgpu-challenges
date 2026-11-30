import gc
import unittest
import weakref

import run_local


class CuteRunnerTest(unittest.TestCase):
    def test_old_case_is_released(self):
        class Value:
            pass

        class Challenge:
            def output_keys(self):
                return ["x"]

        def solve(x):
            pass

        runner = run_local.CuteRunner.__new__(run_local.CuteRunner)
        runner.solve = solve
        runner.challenge = Challenge()
        runner._plan = None
        runner._to_cute = lambda value: value
        runner._compile_entry = lambda args, backings: lambda *args: None
        first = Value()
        first_ref = weakref.ref(first)
        case = {"x": first}
        runner.run(case)
        del first, case
        runner.run({"x": Value()})
        gc.collect()
        self.assertIsNone(first_ref())

    def test_compile_cache_key_includes_layout_and_alignment(self):
        class Tensor:
            element_type = "float16"
            shape = (1, 16)
            stride = (1, 1)

        class Backing:
            device = "cuda:0"

            def __init__(self, stride, pointer):
                self._stride = stride
                self._pointer = pointer

            def stride(self):
                return self._stride

            def data_ptr(self):
                return self._pointer

            def element_size(self):
                return 2

        tensor = Tensor()

        def key(backing):
            return run_local._cute_call_key([tensor], {id(tensor): backing})

        self.assertNotEqual(key(Backing((16, 1), 128)), key(Backing((32, 1), 128)))
        self.assertNotEqual(key(Backing((16, 1), 128)), key(Backing((16, 1), 130)))


if __name__ == "__main__":
    unittest.main()
