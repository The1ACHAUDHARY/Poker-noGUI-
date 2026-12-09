"""
Texas Hold'em - single player vs AI opponents.

Run:  python poker.py
Needs only the Python standard library (Python 3.8+).

Controls on your turn:
  f          fold
  c          check / call
  r <amount> raise (or bet) TO <amount>, e.g. "r 120"
  a          all-in
  h          help
  q          quit
"""

import os
import random
import sys
import time

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
STARTING_CHIPS = 1000
HANDS_PER_LEVEL = 8                      # blinds go up every N hands
BLIND_LEVELS = [(10, 20), (15, 30), (25, 50), (50, 100), (75, 150),
                (100, 200), (150, 300), (200, 400), (300, 600), (500, 1000)]
AI_DELAY = 0.8                           # seconds between AI actions (0 = instant)
SIM_ITERATIONS = 400                     # Monte Carlo samples per AI decision

# Enable ANSI colours on Windows terminals
if os.name == "nt":
    os.system("")
USE_COLOR = sys.stdout.isatty() or "PYCHARM_HOSTED" in os.environ


def color(text, code):
    return f"\033[{code}m{text}\033[0m" if USE_COLOR else text


def bold(t): return color(t, "1")
def dim(t): return color(t, "2")
def red(t): return color(t, "31")
def green(t): return color(t, "32")
def yellow(t): return color(t, "33")
def cyan(t): return color(t, "36")


# ----------------------------------------------------------------------------
# Cards: an int 0..51.  rank = c // 4 (0 = two ... 12 = ace), suit = c % 4
# ----------------------------------------------------------------------------
RANK_CHARS = "23456789TJQKA"
SUIT_CHARS = ["♠", "♥", "♦", "♣"]   # spade heart diamond club
RANK_NAMES = ["Two", "Three", "Four", "Five", "Six", "Seven", "Eight",
              "Nine", "Ten", "Jack", "Queen", "King", "Ace"]
RANK_PLURALS = ["Twos", "Threes", "Fours", "Fives", "Sixes", "Sevens", "Eights",
                "Nines", "Tens", "Jacks", "Queens", "Kings", "Aces"]


def card_str(c):
    r, s = c // 4, c % 4
    text = RANK_CHARS[r] + SUIT_CHARS[s]
    return red(text) if s in (1, 2) else bold(text)


def cards_str(cards):
    return " ".join(card_str(c) for c in cards)


# ----------------------------------------------------------------------------
# Hand evaluation (best 5 of 5-7 cards). Higher score = better hand.
# ----------------------------------------------------------------------------
def _straight_high(mask):
    """Return rank of the straight's top card for a 13-bit rank mask, or -1."""
    ext = (mask << 1) | ((mask >> 12) & 1)      # ace also counts as low
    for top in range(13, 3, -1):
        if (ext >> (top - 4)) & 0b11111 == 0b11111:
            return top - 1
    return -1


def _score(category, kickers):
    s = category
    for i in range(5):
        s = s * 14 + (kickers[i] + 1 if i < len(kickers) else 0)
    return s


def evaluate(cards):
    counts = [0] * 13
    suit_masks = [0, 0, 0, 0]
    suit_counts = [0, 0, 0, 0]
    mask = 0
    for c in cards:
        r, s = c // 4, c % 4
        counts[r] += 1
        suit_masks[s] |= 1 << r
        suit_counts[s] += 1
        mask |= 1 << r

    flush_suit = next((s for s in range(4) if suit_counts[s] >= 5), -1)
    if flush_suit >= 0:
        sh = _straight_high(suit_masks[flush_suit])
        if sh >= 0:
            return _score(8, [sh])

    quads, trips, pairs, singles = [], [], [], []
    for r in range(12, -1, -1):
        n = counts[r]
        if n == 4: quads.append(r)
        elif n == 3: trips.append(r)
        elif n == 2: pairs.append(r)
        elif n == 1: singles.append(r)

    if quads:
        q = quads[0]
        kicker = next(r for r in range(12, -1, -1) if r != q and counts[r])
        return _score(7, [q, kicker])
    if trips and (len(trips) > 1 or pairs):
        second = max(trips[1] if len(trips) > 1 else -1, pairs[0] if pairs else -1)
        return _score(6, [trips[0], second])
    if flush_suit >= 0:
        top = [r for r in range(12, -1, -1) if suit_masks[flush_suit] >> r & 1][:5]
        return _score(5, top)
    sh = _straight_high(mask)
    if sh >= 0:
        return _score(4, [sh])
    if trips:
        return _score(3, [trips[0]] + singles[:2])
    if len(pairs) >= 2:
        kicker = max(pairs[2] if len(pairs) > 2 else -1, singles[0] if singles else -1)
        return _score(2, [pairs[0], pairs[1], kicker])
    if pairs:
        return _score(1, [pairs[0]] + singles[:3])
    return _score(0, singles[:5])


def describe(score):
    digits = []
    s = score
    for _ in range(5):
        digits.append(s % 14 - 1)
        s //= 14
    cat = s
    k = digits[::-1]
    if cat == 8:
        return "Royal Flush" if k[0] == 12 else f"Straight Flush, {RANK_NAMES[k[0]]} high"
    if cat == 7: return f"Four {RANK_PLURALS[k[0]]}"
    if cat == 6: return f"Full House, {RANK_PLURALS[k[0]]} over {RANK_PLURALS[k[1]]}"
    if cat == 5: return f"Flush, {RANK_NAMES[k[0]]} high"
    if cat == 4: return f"Straight, {RANK_NAMES[k[0]]} high"
    if cat == 3: return f"Three {RANK_PLURALS[k[0]]}"
    if cat == 2: return f"Two Pair, {RANK_PLURALS[k[0]]} and {RANK_PLURALS[k[1]]}"
    if cat == 1: return f"Pair of {RANK_PLURALS[k[0]]}"
    return f"{RANK_NAMES[k[0]]} High"


def equity(hole, board, n_opponents, iterations=None):
    """Monte Carlo estimate of win chance vs n random opponent hands."""
    iterations = iterations or SIM_ITERATIONS
    if n_opponents <= 0:
        return 1.0
    used = set(hole) | set(board)
    deck = [c for c in range(52) if c not in used]
    need = n_opponents * 2 + (5 - len(board))
    wins = 0.0
    for _ in range(iterations):
        sample = random.sample(deck, need)
        full_board = board + sample[:5 - len(board)]
        rest = sample[5 - len(board):]
        mine = evaluate(hole + full_board)
        best, ties = True, 0
        for i in range(n_opponents):
            theirs = evaluate(rest[2 * i:2 * i + 2] + full_board)
            if theirs > mine:
                best = False
                break
            if theirs == mine:
                ties += 1
        if best:
            wins += 1.0 / (ties + 1)
    return wins / iterations


# ----------------------------------------------------------------------------
# Players
# ----------------------------------------------------------------------------
# tight: extra equity needed to call, aggro: how often it raises, bluff: bluff rate
AI_STYLES = {
    "Rock":    dict(tight=0.08, aggro=0.30, bluff=0.03),
    "Maniac":  dict(tight=-0.05, aggro=0.85, bluff=0.25),
    "Station": dict(tight=-0.08, aggro=0.10, bluff=0.02),
    "Shark":   dict(tight=0.02, aggro=0.60, bluff=0.12),
    "Grinder": dict(tight=0.04, aggro=0.45, bluff=0.07),
}
AI_ROSTER = [("Vik", "Shark"), ("Odessa", "Rock"), ("June", "Maniac"),
             ("Bram", "Station"), ("Lotte", "Grinder")]


class Player:
    def __init__(self, name, is_human=False, style=None):
        self.name = name
        self.is_human = is_human
        self.style_name = style
        self.style = AI_STYLES.get(style)
        self.chips = STARTING_CHIPS
        self.out = False
        self.reset()

    def reset(self):
        self.hole = []
        self.folded = self.out
        self.all_in = False
        self.bet = 0          # chips put in on this street
        self.total_bet = 0    # chips put in this hand
        self.last_action = ""

    @property
    def can_act(self):
        return not self.folded and not self.all_in and not self.out


# ----------------------------------------------------------------------------
# Game
# ----------------------------------------------------------------------------
class Game:
    def __init__(self, n_opponents):
        self.players = [Player("You", is_human=True)]
        for name, style in AI_ROSTER[:n_opponents]:
            self.players.append(Player(name, style=style))
        self.dealer = -1
        self.hand_no = 0
        self.sb, self.bb = BLIND_LEVELS[0]
        self.board = []
        self.deck = []
        self.current_bet = 0
        self.min_raise = 0

    # ---- helpers -----------------------------------------------------------
    @property
    def human(self):
        return self.players[0]

    def next_seat(self, i, pred=lambda p: not p.out):
        n = len(self.players)
        for step in range(1, n + 1):
            j = (i + step) % n
            if pred(self.players[j]):
                return j
        return i

    def in_hand(self):
        return [p for p in self.players if not p.folded and not p.out]

    def actors(self):
        return [p for p in self.players if p.can_act]

    def pot(self):
        return sum(p.total_bet for p in self.players)

    def put_in(self, p, amount):
        amount = min(amount, p.chips)
        p.chips -= amount
        p.bet += amount
        p.total_bet += amount
        if p.chips == 0:
            p.all_in = True
        return amount

    def pause(self, secs=None):
        secs = AI_DELAY if secs is None else secs
        if secs:
            time.sleep(secs)

    # ---- display -----------------------------------------------------------
    def show_table(self, reveal=False):
        print()
        print(dim("-" * 62))
        street = {0: "Pre-flop", 3: "Flop", 4: "Turn", 5: "River"}[len(self.board)]
        board = cards_str(self.board) if self.board else dim("(no cards yet)")
        print(f" {bold(street):<20} Board: {board}")
        print(f" Pot: {yellow(str(self.pot()))}    Blinds {self.sb}/{self.bb}")
        print(dim("-" * 62))
        for i, p in enumerate(self.players):
            if p.out:
                print(dim(f"   {p.name:<8} busted"))
                continue
            tag = "D" if i == self.dealer else " "
            label = p.name if p.is_human else f"{p.name} ({p.style_name})"
            if p.is_human or reveal and not p.folded:
                cards = cards_str(p.hole)
            elif p.folded:
                cards = dim("-- --")
            else:
                cards = dim("## ##")
            status = ""
            if p.folded: status = dim("folded")
            elif p.all_in: status = red("ALL-IN")
            bet = f"bet {p.bet}" if p.bet else ""
            line = f" {tag} {label:<18} {p.chips:>6}  {cards}  {bet:<9} {status}"
            print(dim(line) if p.folded else line)
        print(dim("-" * 62))

    def log(self, msg):
        print("  " + msg)

    # ---- actions -----------------------------------------------------------
    def apply(self, p, action, amount=0):
        """action: fold | check | call | raise (amount = raise TO). Returns True if bet went up."""
        to_call = self.current_bet - p.bet
        if action == "fold":
            p.folded = True
            p.last_action = "folds"
        elif action == "check":
            p.last_action = "checks"
        elif action == "call":
            paid = self.put_in(p, to_call)
            p.last_action = f"calls {paid}" + (" (all-in)" if p.all_in else "")
        elif action == "raise":
            target = min(amount, p.bet + p.chips)
            self.put_in(p, target - p.bet)
            verb = "bets" if self.current_bet == 0 else "raises to"
            p.last_action = f"{verb} {p.bet}" + (" (all-in)" if p.all_in else "")
            if p.bet > self.current_bet:
                if p.bet - self.current_bet >= self.min_raise:
                    self.min_raise = p.bet - self.current_bet
                self.current_bet = p.bet
                return True
        return False

    def human_turn(self, p):
        self.show_table()
        to_call = min(self.current_bet - p.bet, p.chips)
        if len(self.board) >= 3:
            print(f"  Your hand: {cyan(describe(evaluate(p.hole + self.board)))}")
        min_to = min(self.current_bet + self.min_raise, p.bet + p.chips)
        max_to = p.bet + p.chips
        can_raise = p.chips > to_call and len(self.actors()) > 1
        opts = ["[f]old"]
        opts.append(f"[c]all {to_call}" if to_call > 0 else "[c]heck")
        if can_raise:
            word = "raise" if self.current_bet else "bet"
            opts.append(f"[r] <amt> {word} to {min_to}-{max_to}")
            opts.append("[a]ll-in")
        print("  " + bold("Your move: ") + "  ".join(opts))
        while True:
            try:
                raw = input("  > ").strip().lower()
            except EOFError:
                raw = "q"
            if not raw:
                continue
            cmd, *rest = raw.split()
            if cmd in ("q", "quit", "exit"):
                print("Thanks for playing!")
                sys.exit(0)
            if cmd in ("h", "help", "?"):
                print(__doc__)
                continue
            if cmd in ("f", "fold"):
                if to_call == 0:
                    print("  Nothing to call - checking instead of folding.")
                    return "check", 0
                return "fold", 0
            if cmd in ("c", "call", "check", "k"):
                return ("call", 0) if to_call > 0 else ("check", 0)
            if cmd in ("a", "allin", "all-in", "shove"):
                if p.chips <= to_call:
                    return "call", 0
                return "raise", max_to
            if cmd in ("r", "raise", "b", "bet"):
                if not can_raise:
                    print("  You can't raise here.")
                    continue
                if not rest or not rest[0].isdigit():
                    print(f"  Type an amount, e.g. r {min_to}")
                    continue
                amt = int(rest[0])
                if amt >= max_to:
                    return "raise", max_to
                if amt < min_to:
                    print(f"  Minimum is {min_to}.")
                    continue
                return "raise", amt
            print("  Unknown command. Type h for help.")

    def ai_turn(self, p):
        st = p.style
        opponents = len(self.in_hand()) - 1
        eq = equity(p.hole, self.board, opponents)
        to_call = min(self.current_bet - p.bet, p.chips)
        pot = self.pot()
        rel = eq * (opponents + 1)          # 1.0 = average strength at this table
        r = random.random()
        can_raise = p.chips > to_call and len(self.actors()) > 1

        def raise_to(frac):
            size = max(self.min_raise, int(pot * frac / self.sb) * self.sb)
            target = self.current_bet + size
            if target >= (p.bet + p.chips) * 0.8:   # nearly everything: just shove
                target = p.bet + p.chips
            return min(target, p.bet + p.chips)

        # short stack: push or fold
        if can_raise and p.chips <= 8 * self.bb and rel > 1.3 - st["aggro"] * 0.2:
            return "raise", p.bet + p.chips

        if to_call == 0:
            if can_raise and rel > 1.35 - st["aggro"] * 0.35 and r < 0.35 + st["aggro"] * 0.6:
                return "raise", raise_to(0.4 + min(rel, 3) * 0.2)
            if can_raise and r < st["bluff"]:
                return "raise", raise_to(0.5)
            return "check", 0

        pot_odds = to_call / (pot + to_call)
        caution = 0.15 * min(1.0, to_call / max(pot, 1))
        needed = pot_odds + st["tight"] + caution
        cheap = to_call <= self.bb and not self.board and rel > 0.7 + st["tight"] * 3
        if eq >= needed or cheap:
            if can_raise and rel > 1.7 - st["aggro"] * 0.4 and r < st["aggro"] * 0.8:
                return "raise", raise_to(0.6 + min(rel, 3) * 0.15)
            return "call", 0
        if can_raise and r < st["bluff"] * 0.5 and to_call < pot * 0.5:
            return "raise", raise_to(0.7)
        return "fold", 0

    # ---- betting -----------------------------------------------------------
    def betting_round(self, start):
        """Returns False if the hand ended because everyone else folded."""
        pending = {id(p) for p in self.actors()}
        i = start
        while pending:
            if len(self.in_hand()) == 1:
                return False
            p = self.players[i]
            if id(p) in pending:
                pending.discard(id(p))
                if p.can_act and not (len(self.actors()) == 1 and p.bet >= self.current_bet):
                    if p.is_human:
                        action, amt = self.human_turn(p)
                    else:
                        self.pause()
                        action, amt = self.ai_turn(p)
                    raised = self.apply(p, action, amt)
                    who = bold(p.name)
                    msg = f"{who} {p.last_action}"
                    self.log(green(msg) if "raise" in p.last_action or "bets" in p.last_action
                             else msg)
                    if raised:
                        pending |= {id(q) for q in self.actors() if q is not p}
            i = (i + 1) % len(self.players)
        return len(self.in_hand()) > 1

    # ---- hand flow ---------------------------------------------------------
    def play_hand(self):
        self.hand_no += 1
        level = min((self.hand_no - 1) // HANDS_PER_LEVEL, len(BLIND_LEVELS) - 1)
        new_blinds = BLIND_LEVELS[level]
        if new_blinds != (self.sb, self.bb):
            self.sb, self.bb = new_blinds
            print(yellow(f"\n*** Blinds go up to {self.sb}/{self.bb} ***"))

        for p in self.players:
            p.reset()
        self.board = []
        self.deck = list(range(52))
        random.shuffle(self.deck)
        self.dealer = self.next_seat(self.dealer)

        alive = [p for p in self.players if not p.out]
        if len(alive) == 2:      # heads-up: dealer posts small blind
            sb_i = self.dealer
        else:
            sb_i = self.next_seat(self.dealer)
        bb_i = self.next_seat(sb_i)

        print("\n" + bold(f"=== Hand #{self.hand_no} ===") +
              f"  Dealer: {self.players[self.dealer].name}")
        sbp, bbp = self.players[sb_i], self.players[bb_i]
        self.log(f"{sbp.name} posts small blind {self.put_in(sbp, self.sb)}")
        self.log(f"{bbp.name} posts big blind {self.put_in(bbp, self.bb)}")
        self.current_bet = self.bb
        self.min_raise = self.bb

        for _ in range(2):
            for p in alive:
                p.hole.append(self.deck.pop())
        print(f"  Your cards: {cards_str(self.human.hole)}")

        if not self.betting_round(self.next_seat(bb_i)):
            return self.finish_by_fold()

        for name, n in (("Flop", 3), ("Turn", 1), ("River", 1)):
            for p in self.players:
                p.bet = 0
            self.current_bet = 0
            self.min_raise = self.bb
            self.deck.pop()                       # burn
            self.board += [self.deck.pop() for _ in range(n)]
            running_out = len(self.actors()) <= 1
            if running_out:
                self.pause(AI_DELAY * 1.5)
            print(f"\n  {bold(name)}: {cards_str(self.board)}")
            if not running_out and not self.betting_round(self.next_seat(self.dealer)):
                return self.finish_by_fold()

        return self.showdown()

    def finish_by_fold(self):
        winner = self.in_hand()[0]
        won = self.pot()
        winner.chips += won
        print()
        self.log(yellow(f"{winner.name} wins {won} - everyone else folded."))

    def showdown(self):
        self.show_table(reveal=True)
        contenders = self.in_hand()
        scores = {id(p): evaluate(p.hole + self.board) for p in contenders}
        for p in contenders:
            self.log(f"{p.name:<8} {cards_str(p.hole)}  {describe(scores[id(p)])}")

        # seat order starting left of the dealer (gets odd chips first)
        order = []
        i = self.dealer
        for _ in range(len(self.players)):
            i = (i + 1) % len(self.players)
            order.append(self.players[i])

        levels = sorted({p.total_bet for p in contenders})
        prev = 0
        for lv in levels:
            amount = sum(max(0, min(p.total_bet, lv) - prev) for p in self.players)
            eligible = [p for p in contenders if p.total_bet >= lv]
            prev = lv
            if amount == 0:
                continue
            best = max(scores[id(p)] for p in eligible)
            winners = [p for p in order if p in eligible and scores[id(p)] == best]
            share, extra = divmod(amount, len(winners))
            for k, w in enumerate(winners):
                w.chips += share + (1 if k < extra else 0)
            names = " & ".join(w.name for w in winners)
            label = "Main pot" if lv == levels[0] else "Side pot"
            if len(eligible) == 1:
                self.log(dim(f"{names} gets back {amount} uncalled"))
            else:
                self.log(yellow(f"{label} {amount}: {names} wins with {describe(best)}"))

    def bust_players(self):
        for p in self.players:
            if not p.out and p.chips == 0:
                p.out = True
                self.log(red(f"{p.name} is out of chips!"))

    def run(self):
        while True:
            self.play_hand()
            self.bust_players()
            alive = [p for p in self.players if not p.out]
            if self.human.out:
                print(red(bold(f"\nYou busted out on hand #{self.hand_no}. Game over.")))
                return
            if len(alive) == 1:
                print(green(bold(f"\nYou won the tournament in {self.hand_no} hands!")))
                return
            stacks = "  ".join(f"{p.name}:{p.chips}" for p in alive)
            print(dim(f"\n  Stacks - {stacks}"))
            try:
                ans = input("  Press Enter for the next hand (q to quit) ").strip().lower()
            except EOFError:
                ans = "q"
            if ans.startswith("q"):
                print("Thanks for playing!")
                return


def main():
    print(bold("\nTEXAS HOLD'EM") + " - you vs the AI table")
    print(dim(f"Everyone starts with {STARTING_CHIPS} chips. Last player standing wins."))
    print(dim("Opponents: " + ", ".join(f"{n} ({s})" for n, s in AI_ROSTER)))
    while True:
        try:
            raw = input("How many AI opponents? (1-5, default 5) ").strip()
        except EOFError:
            raw = ""
        if not raw:
            n = 5
            break
        if raw.isdigit() and 1 <= int(raw) <= 5:
            n = int(raw)
            break
        print("Please enter a number from 1 to 5.")

    while True:
        Game(n).run()
        try:
            again = input("\nPlay again? (y/n) ").strip().lower()
        except EOFError:
            again = "n"
        if not again.startswith("y"):
            break


if __name__ == "__main__":
    main()
