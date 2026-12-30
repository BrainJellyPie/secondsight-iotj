"""Names of populations and methods as they are printed in the article."""
POP = {'uci': 'Portugal', 'bdg_electricity': 'Electricity', 'bdg_chilledwater': 'Cooling', 'bdg_steam': 'Steam', 'london': 'London', 'swiss': 'Zurich', 'spain': 'Spain', 'denmark': 'Denmark'}
NAME = {'Weekly change': 'Weekly changes', 'Extreme x reliable': 'Extreme and persistent', 'Fixed questions': 'Same traits for all', 'Track record': 'Rare and repeated', 'LORE rule': 'LORE',
        'Contrastive caption': 'Contrastive selection', 'Self-retrieval captioner': 'Self-retrieval network', 'Speaker network': 'Selection network', 'Querier network': 'Sequential network'}
nm = lambda m: NAME.get(m, m)
TRAIT = {'level': 'Total use', 'weekend / workday': 'Weekend and workday', 'Saturday / Sunday': 'Saturday and Sunday', 'Monday / Friday': 'Monday and Friday', 'quietest hour level': 'Night floor', 'low tide level': 'Base load',
         'peak level': 'Peak height', 'hour-to-hour spread': 'Hourly swing', 'centre of the day': 'Center of the day', 'hour of the peak': 'Peak hour', 'hour of the trough': 'Trough hour', 'day-to-day likeness': 'Likeness of days',
         'echo after 24 h': '24-h rhythm', 'echo after 1 h': 'Hourly smoothness', 'echo after 12 h': 'Half-day rhythm', 'typical step': 'Hourly steps', 'hour of steepest rise': 'Steepest rise', 'hour of steepest fall': 'Steepest fall',
         'evening / morning': 'Evening and morning', 'skewness': 'Skewness', 'near-silent hours': 'Near-silent hours', 'spread of daily totals': 'Spread of daily totals', 'flatness of the day': 'Flatness of the day'}


def trait(n):
    if 'share' in n and n[-1] == 'h':
        a, b = n.split()[-1][:-1].split('-')
        return f"{'Workdays' if n.startswith('work') else 'Weekend days'}, {int(a)}:00 to {int(b)}:00"
    return TRAIT.get(n, n[0].upper() + n[1:])
