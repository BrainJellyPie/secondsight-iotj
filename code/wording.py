"""Wording of the sentences (Supplementary Table S3). words(s) writes sentence number s, for example for the reports of Table III."""
from traits import NAMES, J, LV

_H = lambda n: f'{int(n[-6:-4])}:00 and {int(n[-3:-1])}:00'
_AMOUNT = {.5: 'most', .25: 'three in four', .1: 'nine in ten', .05: 'nineteen in twenty'}
_START = 'Relative to its average use, it '                                               # levels, variations, and jumps
_TEXT = {
    'level': ('uses more energy', 'uses less energy'),
    'weekend / workday': ('uses more at weekends relative to workdays', 'uses less at weekends relative to workdays'),
    'Saturday / Sunday': ('uses more on Saturday relative to Sunday', 'uses more on Sunday relative to Saturday'),
    'Monday / Friday': ('uses more on Monday relative to Friday', 'uses more on Friday relative to Monday'),
    'hours above average': ('spends more hours above its average use', 'spends fewer hours above its average use'),
    'flatness of the day': ('spreads its use more evenly over the day', 'concentrates its use more on certain hours of the day'),
    'spread of daily totals': ('has larger differences between the days of the week', 'has smaller differences between the days of the week', _START),
    'quietest hour level': ('uses more in its quietest hour', 'uses less in its quietest hour', _START),
    'low tide level': ('keeps a higher base load', 'keeps a lower base load', _START),
    'peak level': ('has a higher peak', 'has a lower peak', _START),
    'hour-to-hour spread': ('varies more over the week', 'is steadier over the week', _START),
    'typical step': ('changes more from one hour to the next', 'changes less from one hour to the next', _START),
    'largest jump': ('has a larger maximum hourly increase', 'has a smaller maximum hourly increase', _START),
    'largest drop': ('has a larger maximum hourly drop', 'has a smaller maximum hourly drop', _START),
    'skewness': ('has hourly values that are more skewed toward high values', 'has hourly values that are less skewed toward high values'),
    'near-silent hours': ('has more hours below a fifth of its average use', 'has fewer hours below a fifth of its average use'),
    'centre of the day': ('uses its energy later in the day', 'uses its energy earlier in the day'),
    'hour of the peak': ('has its peak later in the day', 'has its peak earlier in the day'),
    'hour of the trough': ('has its quietest hour later in the day', 'has its quietest hour earlier in the day'),
    'hour of steepest rise': ('has its steepest rise later in the day', 'has its steepest rise earlier in the day'),
    'hour of steepest fall': ('has its steepest fall later in the day', 'has its steepest fall earlier in the day'),
    'evening / morning': ('uses more in the evening relative to the morning', 'uses more in the morning relative to the evening'),
    'midday dip': ('uses more after noon relative to the late morning', 'uses less after noon relative to the late morning'),
    'day-to-day likeness': ('repeats the same daily pattern more closely', 'changes its daily pattern more from day to day'),
    'echo after 24 h': ('follows a stronger 24-hour rhythm', 'follows a weaker 24-hour rhythm'),
    'echo after 1 h': ('changes more gradually from hour to hour', 'changes more abruptly from hour to hour'),
    'echo after 12 h': ('has more similar use at times twelve hours apart', 'has less similar use at times twelve hours apart'),
}
_CHANGE = {
    'change of level since last week': ('its use rose', 'its use fell'),
    'change of spread since last week': ('its variation around its average use rose', 'its variation around its average use fell'),
    'change of night share since last week': ('its use shifted to 0:00-3:00 on workdays', 'its use shifted away from 0:00-3:00 on workdays'),
    'change of peak hour since last week': ('its peak shifted later', 'its peak shifted earlier'),
    'change of weekend share since last week': ('its use shifted toward the weekend', 'its use shifted away from the weekend'),
}


def words(s, others='buildings'):
    """If many buildings have the same value, so that the comparison would be wrong, a report states the rank of the building; stated_values.py gives the share of these sentences."""
    n, b = NAMES[int(s) % J], int(s) // J
    a = f'{_AMOUNT[LV[b % 4]]} other {others}'
    if n in _CHANGE:
        return f'Since last week, {_CHANGE[n][b // 4]} relative to {a}.'
    if n in _TEXT:
        t = _TEXT[n]
        return f"{t[2] if len(t) > 2 else 'It '}{t[b // 4]} than {a}."
    return f"It uses {'more' if b < 4 else 'less'} of its energy between {_H(n)} on {'workdays' if n.startswith('work') else 'weekend days'} than {a}."
