# Question Flow

A responsive, installable mobile web app with a vertically snapping practice feed, multiple-choice answers, explanations, flagged review, subject and practice filters, and JSON/CSV imports. Includes six clearly marked sample questions. Questions, answer history, and flags persist in the current browser’s local storage. There is no account sync or PDF/image extraction.

Run `npm start` and open http://localhost:4173. Run `npm test` for import validation checks. On a phone, open the hosted app and use the browser’s Add to Home Screen option when available. Offline caching is available after a successful online visit; hosted sign-in may require a connection.

Use Add questions to upload a JSON/CSV bank or enter questions manually. Downloads include a sample JSON template. JSON requires `question`, `choices` (2–6 distinct strings), `answerIndex` (zero-based), and `explanation`; `subject` is optional. CSV uses headers `question,A,B,C,D,answer,explanation,subject`; answer is a choice letter. Fields containing commas or newlines must be quoted. Imports are validated as a whole before confirmation.

My library supports exporting all questions, removing sample questions, deleting individual questions, and resetting practice history. Exported libraries include questions and correct answers; they do not include practice history or flags. Export before changing browsers or clearing site data.
