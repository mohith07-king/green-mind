# =====================================================
# GREENMIND DOCUMENT ROUTER
# =====================================================

import re
from collections import defaultdict


class DocumentRouter:

    def __init__(self):

        raw_routes = {

            # =================================================
            # ASHRAE 62.1 - VENTILATION
            # =================================================
            "62_1": [
                r"\b62\.?1\b",
                r"\bventilation\b",
                r"\bindoor air quality\b",
                r"\biaq\b",
                r"\bairflow\b",
                r"\bfresh air\b",
                r"\boutdoor air\b",
                r"\bco2\b",
                r"\bdemand controlled ventilation\b",
                r"\bdcv\b",
                r"\boccupanc(y|ies)\b"
            ],

            # =================================================
            # ASHRAE 90.1 - ENERGY EFFICIENCY
            # =================================================
            "90_1": [
                r"\b90\.?1\b",
                r"\benergy codes?\b",
                r"\benergy efficiency\b",
                r"\bhvac efficiency\b",
                r"\beconomizers?\b",
                r"\bminimum efficiency\b",
                r"\blighting power\b",
                r"\bbuilding envelope\b",
                r"\befficien(t|cy)\b",
                r"\benergy savings?\b"
            ],

            # =================================================
            # BACNET / BUILDING AUTOMATION
            # =================================================
            "135": [
                r"\b135\b",
                r"\bbacnet\b",
                r"\bbms\b",
                r"\bbuilding automation\b",
                r"\bcontrols?\b",
                r"\bsensors?\b",
                r"\bcommunication protocols?\b",
                r"\bautomation systems?\b"
            ],

            # =================================================
            # THERMAL COMFORT
            # =================================================
            "55": [
                r"\b55\b",
                r"\bthermal comfort\b",
                r"\bcomfort zone\b",
                r"\btemperature range\b",
                r"\bhumidity limits?\b",
                r"\boccupant comfort\b",
                r"\bpmv\b",
                r"\bset\b",
                r"\boperative temperature\b"
            ],

            # =================================================
            # COMMISSIONING
            # =================================================
            "commisioning": [
                r"\bcommissioning\b",
                r"\bfunctional testing\b",
                r"\bverification\b",
                r"\bacceptance\b",
                r"\bstartup\b",
                r"\btesting procedures\b"
            ],

            # =================================================
            # GUIDELINE 13
            # =================================================
            "guidelines_13": [
                r"\bspecifications?\b",
                r"\bowner requirements?\b",
                r"\bowners project requirements?\b"
            ],

            # =================================================
            # GUIDELINE 14
            # =================================================
            "guidelines_14": [
                r"\bsystems manuals?\b",
                r"\bdocumentation\b",
                r"\bmaintenance procedures?\b"
            ],

            # =================================================
            # GUIDELINE 41
            # =================================================
            "guidelines_41": [
                r"\bmeasurements?\b",
                r"\btemperature sensors?\b",
                r"\bpressure sensors?\b",
                r"\bcalibrations?\b",
                r"\binstrumentation\b"
            ],

            # =================================================
            # HVAC SYSTEMS
            # =================================================
            "hvac": [
                r"\bhvac\b",
                r"\bahu\b",
                r"\bfcu\b",
                r"\bvav\b",
                r"\brtu\b",
                r"\bvrf\b",
                r"\bvfd\b",
                r"\bair handlers?\b",
                r"\bchillers?\b",
                r"\bcooling\b",
                r"\bheating\b",
                r"\bair conditioning\b",
                r"\bboilers?\b",
                r"\bpumps?\b",
                r"\bdampers?\b",
                r"\bvalves?\b",
                r"\bg36\b",
                r"\bsetpoints?\b",
                r"\bequipment\b",
                r"\bcooling towers?\b",
                r"\beconomizers?\b"
            ],

            # =================================================
            # BENCHMARKING
            # =================================================
            "benchmarking": [
                r"\bbenchmarks?\b",
                r"\bbenchmarking\b",
                r"\benergy scores?\b",
                r"\bportfolio manager\b",
                r"\benergy intensity\b",
                r"\beui\b"
            ],

            # =================================================
            # ENERGY AUDIT
            # =================================================
            "energy_audit": [
                r"\baudits?\b",
                r"\benergy audits?\b",
                r"\binspections?\b",
                r"\bassessments?\b"
            ],

            # =================================================
            # ENERGY MANAGEMENT
            # =================================================
            "energy_management": [
                r"\benergy management\b",
                r"\boptimizations?\b",
                r"\benergy savings?\b",
                r"\bmanagement strateg(y|ies)\b",
                r"\boperational efficiency\b",
                r"\benergy consumption\b"
            ],

            # =================================================
            # ENERGY STAR
            # =================================================
            "energy_star": [
                r"\benergy star\b",
                r"\bbest practices?\b",
                r"\bdesign guides?\b",
                r"\bretrofits?\b",
                r"\befficiency improvements?\b"
            ],

            # =================================================
            # MERV
            # =================================================
            "merv_52_2": [
                r"\bmerv\b",
                r"\bfilters?\b",
                r"\bfiltration\b",
                r"\bparticulates?\b",
                r"\bair filters?\b"
            ],

            # =================================================
            # LEGIONELLA
            # =================================================
            "standard_188": [
                r"\b188\b",
                r"\blegionella\b",
                r"\bwater management\b",
                r"\bcooling towers?\b",
                r"\bwater safety\b"
            ],

            # =================================================
            # STANDARD 41
            # =================================================
            "standard_41_series": [
                r"\bmeasurement methods?\b",
                r"\btest procedures?\b",
                r"\binstrument accuracy\b",
                r"\btesting standards?\b"
            ]
        }

        self.routes = {}

        for category, patterns in raw_routes.items():
            self.routes[category] = [
                re.compile(
                    pattern,
                    re.IGNORECASE
                )
                for pattern in patterns
            ]

        self.max_categories = 4

    # =====================================================
    # QUERY CLEANING
    # =====================================================

    def preprocess_query(self, query):

        query = query.lower()
        query = re.sub(r"[^\w\s.]", " ", query)
        query = re.sub(r"\s+", " ", query)

        return query.strip()

    # =====================================================
    # ROUTER
    # =====================================================

    def route_query(self, query):

        query = self.preprocess_query(query)

        scores = defaultdict(int)
        matched_terms = defaultdict(set)

        for category, patterns in self.routes.items():

            for pattern in patterns:

                match = pattern.search(query)

                if match:
                    scores[category] += 1
                    matched_terms[category].add(
                        match.group()
                    )

        # No matches
        if not scores:
            return {
                "categories": [],
                "scores": {},
                "confidence": {},
                "matched_terms": {},
                "expanded_query": query
            }

        categories = sorted(
            scores,
            key=scores.get,
            reverse=True
        )[:self.max_categories]

        total_score = sum(
            scores[c]
            for c in categories
        )

        confidence = {
            c: round(
                scores[c] / total_score,
                2
            )
            for c in categories
        }

        matched_terms = {
            c: sorted(
                list(matched_terms[c])
            )
            for c in categories
        }

        # Query expansion terms
        expansion_terms = []

        for c in categories:
            expansion_terms.extend(
                matched_terms[c]
            )

        expanded_query = (
            query
            + " "
            + " ".join(expansion_terms)
        )

        return {
            "categories": categories,
            "scores": {
                c: scores[c]
                for c in categories
            },
            "confidence": confidence,
            "matched_terms": matched_terms,
            "expanded_query": expanded_query
        }