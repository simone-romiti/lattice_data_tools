

import math
import typing

class PowersOf10:
    @staticmethod
    def x10y_strings(number, decimals: int):
        """ 
        Strings x,y for writing: number=x*10^y
        
        decimals = number of decimal places after the dot in the "a" string
        """
        e_notation = f"{number:.{decimals}e}"
        LR = e_notation.split("e") # strings to the left and right of "e"
        x = LR[0]
        y = str(int(LR[1])) # removing "0", e.g. 1.2e-04
        return (x, y)


class to_LaTeX:
    @staticmethod
    def as_pm(number, error, decimals: int = None,
              dot_symb: typing.Literal["", "\\cdot", "\\times"] = "\\times",
              include_dollars=False):
        """LaTeX ``(value \\pm error) x 10^exp`` in scientific notation.

        The number of decimal places is set by the error (two significant
        digits) unless `decimals` is given.
        """
        if not math.isfinite(number):
            return str(number)
        if error is None or not math.isfinite(error) or error == 0:
            return to_LaTeX.as_x10y(
                number, 3 if decimals is None else decimals, dot_symb,
                include_dollars)
        scale_of = max(abs(number), abs(error))
        exp = int(math.floor(math.log10(scale_of)))
        scale = 10.0 ** exp
        mant, err = number / scale, abs(error) / scale
        if decimals is None:
            decimals = max(0, 1 - int(math.floor(math.log10(err))))
        body = f"{mant:.{decimals}f} \\pm {err:.{decimals}f}"
        if exp == 0:
            res = body
        else:
            res = f"({body}) {dot_symb} 10^{{{exp}}}"
        return res if not include_dollars else "$" + res + "$"

    @staticmethod
    def as_x10y(
        number, decimals: int, 
        dot_symb: typing.Literal["", "\\cdot", "\\times"] = "\\times",
        include_dollars=False):
        x, y = PowersOf10.x10y_strings(number=number, decimals=decimals)
        res = x+f" {dot_symb} 10^{{{y}}}"
        res = res if not include_dollars else "$"+res+"$"
        return res

class to_plain:
    @staticmethod
    def as_pm(number, error):
        """Compact ASCII notation: ``3.2480(22)`` or ``8.51(36)e-1``.

        The number in parentheses is the error in units of the last printed
        digit (same convention as the tables in the documentation).
        """
        if not math.isfinite(number):
            return str(number)
        if error is None or not math.isfinite(error) or error == 0:
            return f"{number:g}"
        exp = int(math.floor(math.log10(max(abs(number), abs(error)))))
        scale = 10.0 ** exp
        mant, err = number / scale, abs(error) / scale
        d = max(0, 1 - int(math.floor(math.log10(err))))
        err_int = int(round(err * 10 ** d))
        s = f"{mant:.{d}f}({err_int})"
        if exp:
            s += f"e{exp}"
        return s
