AGAINST THE SPREAD
==================

An interactive Dash application that answers a single question about NFL
betting, how often does the favorite actually cover the spread? Laying points
on a favorite feels safe, but the long-run results are closer to a coin flip
than most people expect. This app lets a user interrogate that idea across
eras, teams, roles, venues and game types, with four linked Plotly views that
update together.


THE QUESTION IT ANSWERS

A favorite covers when it wins by more than the posted spread. Across every
game with a real line since 1979, favorites cover only about 48.5 percent of
the time, slightly worse than break even once you set pushes aside. The app
turns that headline number into something you can explore. Does the cover rate
move with the size of the spread? Has it drifted across seasons? Do home
favorites behave differently from road favorites? Pick a team and the same
questions apply to just that franchise.


RUNNING IT LOCALLY

Standard Dash setup, Python 3.9 or newer. Entry point is app.py and it
serves on http://127.0.0.1:8050. The dataset is bundled in data/, so it
runs offline with no API keys or external downloads.

    pip install -r requirements.txt
    python app.py

USING THE CONTROLS

There are five inputs down the left side. The season range slider sets the era.
The team dropdown narrows everything to a single franchise, which keeps its
identity through relocations and renames so the Raiders span Oakland, Los
Angeles and Las Vegas. The perspective toggle flips between the favorite's
cover rate and the underdog's. The venue toggle splits by where the favorite
played, and the game type checklist switches regular season and playoffs on or
off. The headline panel and all four plots react to every change.


WHAT'S IN THE VIEWS

The bar chart breaks the cover rate out by spread size, so you can see whether
big favorites are any more reliable than small ones. The line chart traces the
cover rate season by season against the 50 percent break-even line. The
histogram shows how far final results land from the spread, colored by whether
the selected side covered, with the zero line marking the spread itself. The
scatter compares the posted over/under line against the points actually scored,
with the diagonal showing where the total lands exactly on the number.


PROJECT STRUCTURE

    DataVIZ-Final-Project/
        app.py                 the Dash application
        requirements.txt       dependencies
        README.txt
        assets/
            styles.css         auto-loaded by Dash for layout and theme
        data/
            spreadspoke_scores.csv


NOTES

A push, where the final result lands exactly on the number, is neither a cover
nor a miss, so every rate in the app excludes pushes and reports the push count
separately. The app floors the usable range at 1979 because over/under lines
are only recorded consistently from that season forward, even though spreads go
back to 1966. Games with no listed favorite or no spread are dropped, as are
pick'em games, since there is no favorite to evaluate.

The betting data identifies the favorite by a franchise code rather than by
team name, so the app carries a mapping from each historical team name to its
franchise so that a cover can be assigned to the correct side. That mapping is
validated against every game in the file.


DATA

NFL Scores and Betting Data by Toby Crabtree, from Kaggle. The
spreadspoke_scores.csv file is included in the data folder for redundancy so
the project runs without fetching anything.
