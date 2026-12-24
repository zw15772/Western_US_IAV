from __init__ import *

T=Tools()

centimeter_factor = 1/2.54


this_root = rf'D:\Western_US_IAV\\'
data_root = rf'D:\Western_US_IAV\\Data\\'
result_root = rf'D:\Western_US_IAV\\Result\\'
map_width = 8.2 * centimeter_factor
map_height = 8.2 * centimeter_factor

## 2026-12-23 (Wen): all figures in Arial, all text black; pdf.fonttype 42 keeps the text editable in the PDFs
import matplotlib
matplotlib.rcParams.update({'font.family': 'Arial', 'text.color': 'black', 'axes.labelcolor': 'black',
                            'xtick.color': 'black', 'ytick.color': 'black', 'axes.titlecolor': 'black',
                            'legend.labelcolor': 'black', 'pdf.fonttype': 42, 'ps.fonttype': 42,
                            'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic',
                            'mathtext.bf': 'Arial:bold'})   ## 2026-12-23: math text (e.g. R$^2$) in Arial too
