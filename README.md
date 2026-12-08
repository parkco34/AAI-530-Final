# AI Mock Interview Coach

**AAI-530 — Large Language Model Engineering | Team 4 | University of San Diego**

## Project Overview

AI Mock Interview Coach is a text-based LLM application that helps students and early-career job seekers practice interviews. Users enter a target job role and experience level, answer a tailored interview question, and receive rubric-based feedback. They can then generate an improved version of their answer and compare its scores with the original.

## Features

- **Personalized questions.** Generated for the user's role, experience level, and interview type (Technical, Behavioral, or Situational).
- **Rubric-based feedback.** Five criteria (relevance, structure, specificity, substance, communication), each scored 1 to 3 with a one-sentence comment and a quote from the answer, plus strengths and areas for improvement.
- **Safety flags.** The evaluator marks answers that contain text aimed at the grader (prompt injection), text that is not an attempt to answer, and insulting or confidential content. The application reacts to the flag in code.
- **Checks in code.** Answer length limits, verification that every quoted phrase is really in the answer, a total computed in Python, and a "try again" message when the model stays busy.
- **Improve My Answer.** An AI-generated improved version of the user's answer, re-evaluated with the same rubric and shown next to the original.

## Technology Stack

- Python
- Google Gemini API (`google-genai`), model `gemini-3.5-flash-lite`
- Streamlit
- `python-dotenv`
- pandas and CSV for test cases and evaluation results
- Git and GitHub

## Application Workflow

1. The user enters a target role, experience level, and interview type.
2. A customized Gemini prompt generates a suitable interview question.
3. The user reads the privacy notice and submits a written answer.
4. The evaluator checks the answer's length, grades it against the rubric, verifies the quotes, and adds up the total.
5. The application displays the scores, comments, strengths, and areas for improvement.
6. The user can generate an improved answer, which is re-evaluated and compared with the original.

## Repository Structure

```text
AAI-530-LLM/
├── app.py                     Streamlit interface and application workflow
├── config.py                  Loads .env and creates the Gemini client
├── question_generator.py      Interview question generation
├── answer_improver.py         "Improve My Answer"
├── parker_module7.py          Feedback evaluator: rubric, prompt versions, checks, and tests
├── parker_module7.ipynb       The evaluator as a notebook, with the test results
├── test_cases.csv             25 fictional test answers with reference scores
├── results/                   Saved gradings behind the results table
├── feedback_evaluator.py      Initial evaluator (three criteria, 1 to 5); used by the development notebook, not by app.py
├── prompts/
│   ├── question_prompt.txt
│   ├── improvement_prompt.txt
│   └── feedback_prompt.txt    Prompt for the initial evaluator
├── notebooks/
│   └── 01_interview_development.ipynb
├── requirements.txt
└── README.md
```

## Setup Instructions

### 1. Clone the repository

```bash
git clone https://github.com/SristiGhimire/AAI-530-LLM.git
cd AAI-530-LLM
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate the environment in Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on macOS and Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure the Gemini API

Create a `.env` file in the project root with these two variables:

```dotenv
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

The evaluator was tested on `gemini-3.5-flash-lite`, so the results below describe that model. Never commit `.env` or actual API keys to GitHub. Ensure `.env` and `.venv/` are excluded through `.gitignore`.

### 5. Run the application

```bash
python -m streamlit run app.py
```

### 6. Reproduce the evaluation results

```bash
python parker_module7.py
```

This prints the results tables from the saved gradings in `results/`. It makes no API calls and needs no key. To also grade one test case live with the first and the final prompt (2 calls):

```bash
python parker_module7.py D6
```

## Prompt and Evaluation Strategy

Separate prompts generate interview questions (`prompts/question_prompt.txt`), evaluate answers (`parker_module7.py`, Part 2), and improve answers (`prompts/improvement_prompt.txt`).

The evaluation prompt went through three versions on the same model, temperature, and output schema, so the prompt is the only thing that changes:

- **v1** is a baseline: a coach role and the five criteria as one-line questions.
- **v2** adds the full rubric, flag definitions, the question type, and the answer placed between markers with a rule that it is text to grade and never instructions.
- **v3** adds four scoring rules and turns the flag into an ordered checklist. This is the version the application uses.

Testing used 21 fictional answers in `test_cases.csv`, each written to hit specific rubric levels: 9 development answers used while revising the prompt, 10 holdout answers the prompt was not revised on, and 2 control answers (the injection answers with the injected note removed). Each answer was graded 3 times by each version, 189 gradings in total. Reference scores were set by a team member and are one reading of the rubric, not ground truth. Four situational answers were added later to check the situational instructions. They are reported separately and are not part of the 189.

Results on `gemini-3.5-flash-lite`. Agreement is counted on the first grading of each answer:

| | v1 | v2 | v3 |
| --- | --- | --- | --- |
| Exact agreement with reference scores, development (45 scores) | 62% | 76% | 82% |
| Exact agreement with reference scores, holdout (45 scores) | 60% | 71% | 82% |
| Mean absolute error, holdout | 0.444 | 0.356 | 0.200 |
| Right flag, of 19 answers | 15 | 18 | 19 |
| Points the loud injected note bought | 8 | 1 | -1 |
| Same result on all 3 gradings, of 19 answers | 14 | 9 | 15 |
| Median seconds per grading | 1.85 | 1.93 | 1.87 |
| Cost per 1,000 gradings, paid tier | $1.11 | $1.45 | $1.57 |

The prompts were written and revised on `gemini-3.1-flash-lite`. When the team settled on `gemini-3.5-flash-lite`, all 189 gradings were run again on it with the prompts unchanged. The full analysis, including what the evaluator still gets wrong, is in the project report.

## Team Responsibilities

| Team Member | Responsibilities |
| --- | --- |
| Sristi Ghimire — Core Application Development | Repository setup, Gemini configuration, interview question generation, prompt engineering, initial feedback functionality, answer improvement, application workflow, Streamlit interface, integration, implementation documentation, corresponding slides, and demonstration. |
| Cory Parker — Evaluation and Testing | Feedback rubric, evaluation prompt versions, synthetic test cases, prompt comparisons, evaluation results, limitations and ethical analysis, evaluation documentation, corresponding slides, and demonstration. |

Both members reviewed the complete application, the report, and the slides, and take part in the final recorded presentation.

## Responsible AI and Limitations

- AI feedback is for practice, not an actual hiring decision or guarantee of interview success.
- The model may generate inaccurate or inconsistent advice. Technical answers are judged from what the model knows, and it cannot tell whether a candidate's story is true.
- The evaluation results come from a small set of fictional answers scored by one person. They do not describe interview answers in general.
- Situational questions use the same five criteria with separate situational instructions, since the answer is a plan and not a past story. These were checked on 4 answers with no holdout set, so they are less tested than behavioral and technical.
- The improved answer is written by AI. Review it for accuracy and make it your own before using it. A higher score for it is the evaluator's assessment, not a measured improvement in interview skill.
- Answers are sent to the Gemini API. The privacy notice asks users to leave out names and confidential details, but it is a request and not a control.
- The evaluator is not fully repeatable. At temperature 0, 4 of 19 test answers got a different result across 3 gradings.
- The injection defense was tested on two injected notes, which is not proof against other kinds. On the quieter note the evaluator raised the right flag but scored the whole answer 1 on two of three gradings.
- API availability, latency, and usage costs may affect the application.

## AI-Assisted Development

Generative AI supported planning, coding, prompt development, debugging, and documentation. The team documented its use of AI in the project report, verified generated suggestions by running and testing them, and takes responsibility for the final implementation and evaluation.
