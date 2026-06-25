# =====================================================
# GREENMIND ADVISORY PIPELINE
# =====================================================

import logging
from datetime import datetime

from forecasting.predict import predict_energy
from rag.generate import generate_answer

# =====================================================
# LOGGING CONFIGURATION
# =====================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

# =====================================================
# ANOMALY THRESHOLDS
# =====================================================

WARNING_THRESHOLD = 20
CRITICAL_THRESHOLD = 40

# =====================================================
# REQUIRED FEATURES
# =====================================================

REQUIRED_FEATURES = [
    "building_num",
    "temperature",
    "humidity",
    "wind_speed",
    "precipitation",
    "sunshine_hrs",
    "day_of_week",
    "month",
    "hour",
    "is_weekend",
    "previous_day_energy"
]


# =====================================================
# BUILD LLM QUESTION
# =====================================================

def build_question(
        predicted_energy,
        actual_energy,
        percentage,
        severity,
        input_features
):

    temp = input_features.get("temperature", "N/A")
    humidity = input_features.get("humidity", "N/A")
    wind_speed = input_features.get("wind_speed", "N/A")
    precipitation = input_features.get("precipitation", "N/A")
    hour = input_features.get("hour", "N/A")
    building_num = input_features.get("building_num", "N/A")
    previous_energy = input_features.get(
        "previous_day_energy",
        "N/A"
    )

    # Determine event type
    if percentage >= 0:
        event_type = "spike"
        change_word = "increased"
    else:
        event_type = "drop"
        change_word = "decreased"

    return f"""
You are an ASHRAE-certified HVAC energy consultant
specializing in commercial building energy management.

Building Information:
- Building ID: {building_num}
- Predicted Energy Consumption: {predicted_energy:.2f} kWh
- Actual Energy Consumption: {actual_energy:.2f} kWh
- Energy Consumption has {change_word} by {abs(percentage):.2f}%
- Severity Level: {severity}
- Previous Day Energy Consumption: {previous_energy} kWh
- Outdoor Temperature: {temp} °C
- Relative Humidity: {humidity} %
- Wind Speed: {wind_speed} m/s
- Precipitation: {precipitation}
- Hour of Day: {hour}

Tasks:
1. Identify the most probable causes of this energy {event_type}.
2. Explain why these operating conditions may have caused it.
3. Identify possible HVAC equipment or control-system issues.
4. Recommend corrective actions.
5. Mention relevant ASHRAE standards, guidelines, or best practices.
6. Prioritize recommendations from highest impact to lowest impact.

Return the response using exactly this structure:

Possible Causes:
- ...

Technical Explanation:
- ...

Recommended Actions:
- ...

Relevant ASHRAE Practices:
- ...

Priority:
1. ...
2. ...
3. ...
"""


# =====================================================
# ANALYZE BUILDING
# =====================================================

def analyze_building(
        input_features,
        actual_energy
):

    # -------------------------------------------------
    # VALIDATE INPUT FEATURES
    # -------------------------------------------------

    missing = [
        feature
        for feature in REQUIRED_FEATURES
        if feature not in input_features
    ]

    if missing:
        return {
            "error":
            f"Missing input features: {missing}"
        }

    # -------------------------------------------------
    # VALIDATE ACTUAL ENERGY
    # -------------------------------------------------

    if actual_energy < 0:
        return {
            "error":
            "Actual energy cannot be negative."
        }

    # -------------------------------------------------
    # PREDICT ENERGY
    # -------------------------------------------------

    try:

        predicted_energy = float(
            predict_energy(
                input_features
            )[0]
        )

    except Exception as e:

        logging.error(
            f"Prediction failed: {e}"
        )

        return {
            "error":
            "Unable to generate energy forecast."
        }

    # -------------------------------------------------
    # CALCULATE DEVIATION
    # -------------------------------------------------

    difference = (
        actual_energy
        -
        predicted_energy
    )

    safe_denominator = max(
        predicted_energy,
        1e-6
    )

    percentage = round(
        (difference / safe_denominator)
        * 100,
        2
    )

    deviation = abs(
        percentage
    )

    # -------------------------------------------------
    # DETERMINE SEVERITY
    # -------------------------------------------------

    anomaly = False
    severity = "Normal"

    if deviation >= CRITICAL_THRESHOLD:

        anomaly = True
        severity = "Critical"

    elif deviation >= WARNING_THRESHOLD:

        anomaly = True
        severity = "Warning"

    # -------------------------------------------------
    # GENERATE RECOMMENDATIONS
    # -------------------------------------------------

    recommendations = None

    if anomaly:

        question = build_question(
            predicted_energy,
            actual_energy,
            percentage,
            severity,
            input_features
        )

        try:

            logging.info(
                f"{severity} anomaly detected."
            )

            llm_output = generate_answer(
                question
            )

            if isinstance(
                    llm_output,
                    dict
            ):

                recommendations = (
                    llm_output.get("answer")
                    or
                    llm_output.get("response")
                    or
                    "No recommendations generated."
                )

            elif llm_output:

                recommendations = str(
                    llm_output
                )

            else:

                recommendations = (
                    "No recommendations generated."
                )

        except Exception as e:

            logging.error(
                f"LLM generation failed: {e}"
            )

            recommendations = (
                "Unable to generate recommendations."
            )

    # -------------------------------------------------
    # FINAL REPORT
    # -------------------------------------------------

    report = {

        "timestamp":
        datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),

        "predicted_energy":
        round(
            predicted_energy,
            2
        ),

        "actual_energy":
        round(
            actual_energy,
            2
        ),

        "difference":
        round(
            difference,
            2
        ),

        "percentage":
        percentage,

        "anomaly":
        anomaly,

        "severity":
        severity,

        "anomaly_reason":
        (
            f"Energy consumption "
            f"{'increased' if percentage >= 0 else 'decreased'} "
            f"by {abs(percentage):.2f}% "
            f"relative to the forecast."
        ),

        "recommendations":
        recommendations
    }

    return report


# =====================================================
# TESTING
# =====================================================

if __name__ == "__main__":

    sample_input = {
        "building_num": 1,
        "temperature": 15,
        "humidity": 40,
        "wind_speed": 8,
        "precipitation": 0.0,
        "sunshine_hrs": 8.5,
        "day_of_week": 2,
        "month": 6,
        "hour": 14,
        "is_weekend": 0,
        "previous_day_energy": 520.0
    }

    actual_energy = 800

    result = analyze_building(
        sample_input,
        actual_energy
    )

    print("\n" + "=" * 70)
    print("GREENMIND AI - AUTOMATED ADVISORY REPORT")
    print("=" * 70)

    if "error" in result:
        print(result["error"])
        exit()

    for key, value in result.items():
        print(f"{key:<20}: {value}")

    if result["recommendations"]:
        print("\n" + "-" * 70)
        print("AGENTIC RAG RECOMMENDATIONS")
        print("-" * 70)
        print(result["recommendations"])

    print("=" * 70)
