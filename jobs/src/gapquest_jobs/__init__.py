"""GapQuest data jobs.

Pipeline: fetch occurrence records -> snap to a ~1 km grid -> estimate, for every
(species, cell) pair, the probability that the species is present but has not been
recorded yet -> turn the best gaps into quests.
"""

__version__ = "0.1.0"
