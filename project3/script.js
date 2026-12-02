const form =
    document.getElementById(
        "predictionForm"
    );


const loading =
    document.getElementById(
        "loading"
    );


const result =
    document.getElementById(
        "result"
    );


const predictButton =
    document.getElementById(
        "predictButton"
    );


// ======================================================
// FORM SUBMIT
// ======================================================

form.addEventListener(
    "submit",
    async function(event) {

        event.preventDefault();


        // ----------------------------------------------
        // Hide previous result
        // ----------------------------------------------

        result.classList.add(
            "hidden"
        );


        // ----------------------------------------------
        // Show loading
        // ----------------------------------------------

        loading.classList.remove(
            "hidden"
        );


        predictButton.disabled =
            true;


        // ----------------------------------------------
        // Collect form data
        // ----------------------------------------------

        const data = {

            gender:
                document.getElementById(
                    "gender"
                ).value,

            age:
                document.getElementById(
                    "age"
                ).value,

            city:
                document.getElementById(
                    "city"
                ).value,

            profession:
                document.getElementById(
                    "profession"
                ).value,

            academic_pressure:
                document.getElementById(
                    "academic_pressure"
                ).value,

            work_pressure:
                document.getElementById(
                    "work_pressure"
                ).value,

            cgpa:
                document.getElementById(
                    "cgpa"
                ).value,

            study_satisfaction:
                document.getElementById(
                    "study_satisfaction"
                ).value,

            job_satisfaction:
                document.getElementById(
                    "job_satisfaction"
                ).value,

            sleep_duration:
                document.getElementById(
                    "sleep_duration"
                ).value,

            dietary_habits:
                document.getElementById(
                    "dietary_habits"
                ).value,

            degree:
                document.getElementById(
                    "degree"
                ).value,

            suicidal_thoughts:
                document.getElementById(
                    "suicidal_thoughts"
                ).value,

            work_study_hours:
                document.getElementById(
                    "work_study_hours"
                ).value,

            financial_stress:
                document.getElementById(
                    "financial_stress"
                ).value,

            family_history:
                document.getElementById(
                    "family_history"
                ).value
        };


        console.log(
            "Sending data:",
            data
        );


        try {

            // ------------------------------------------
            // SEND TO FLASK
            // ------------------------------------------

            const response =
                await fetch(
                    "http://127.0.0.1:5000/api/predict",
                    {

                        method:
                            "POST",

                        headers: {

                            "Content-Type":
                                "application/json"

                        },

                        body:
                            JSON.stringify(
                                data
                            )
                    }
                );


            // ------------------------------------------
            // Convert response to JSON
            // ------------------------------------------

            const output =
                await response.json();


            console.log(
                "Backend response:",
                output
            );


            // ------------------------------------------
            // Hide loading
            // ------------------------------------------

            loading.classList.add(
                "hidden"
            );


            predictButton.disabled =
                false;


            // ------------------------------------------
            // Error response
            // ------------------------------------------

            if (
                !response.ok ||
                output.status !==
                "success"
            ) {

                alert(
                    "Prediction Error:\n\n"
                    +
                    output.message
                );

                return;
            }


            // ------------------------------------------
            // DISPLAY RESULT
            // ------------------------------------------

            showResult(
                output
            );

        }


        catch(error) {

            console.error(
                "Connection error:",
                error
            );


            loading.classList.add(
                "hidden"
            );


            predictButton.disabled =
                false;


            alert(
                "Cannot connect to Flask backend.\n\n"
                +
                "Make sure you run:\n"
                +
                "python backend/app.py"
            );

        }

    }
);


// ======================================================
// SHOW RESULT
// ======================================================

function showResult(
    output
) {

    // ----------------------------------------------
    // Probability
    // ----------------------------------------------

    document.getElementById(
        "probability"
    ).innerText =
        output.probability;


    // ----------------------------------------------
    // Risk badge
    // ----------------------------------------------

    const riskBadge =
        document.getElementById(
            "riskBadge"
        );


    riskBadge.innerText =
        output.icon
        + " "
        + output.risk_level
        + " Risk";


    // Remove old classes

    riskBadge.classList.remove(
        "low",
        "moderate",
        "high"
    );


    // Add current class

    riskBadge.classList.add(
        output.risk_class
    );


    // ----------------------------------------------
    // Prediction label
    // ----------------------------------------------

    document.getElementById(
        "predictionLabel"
    ).innerText =
        output.prediction_label;


    // ----------------------------------------------
    // Message
    // ----------------------------------------------

    document.getElementById(
        "resultMessage"
    ).innerText =
        output.message;


    // ----------------------------------------------
    // Result icon
    // ----------------------------------------------

    document.getElementById(
        "resultIcon"
    ).innerText =
        output.icon;


    // ----------------------------------------------
    // Feature stats
    // ----------------------------------------------

    if (
        output.features
    ) {

        document.getElementById(
            "totalPressure"
        ).innerText =
            output.features.total_pressure;


        document.getElementById(
            "totalSatisfaction"
        ).innerText =
            output.features.total_satisfaction;


        document.getElementById(
            "stressIndex"
        ).innerText =
            output.features.stress_index;

    }


    // ----------------------------------------------
    // Show result
    // ----------------------------------------------

    result.classList.remove(
        "hidden"
    );


    // ----------------------------------------------
    // Scroll result into view
    // ----------------------------------------------

    result.scrollIntoView({
        behavior: "smooth",
        block: "center"
    });

}


// ======================================================
// RESET
// ======================================================

function resetAssessment() {

    form.reset();


    result.classList.add(
        "hidden"
    );


    window.scrollTo({

        top:
            document.getElementById(
                "assessment"
            ).offsetTop - 80,

        behavior:
            "smooth"

    });

}

