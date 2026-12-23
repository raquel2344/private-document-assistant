# Private Document Assistant

This assistant answers questions about Texas pest control law using only the documents I give it, and it runs on a machine I own. The questions and the documents never leave it.

I work in my family's pest control business, where a wrong answer about a deadline or a pesticide is a real problem. I wanted to know if a small local model could be trusted with those documents, so I built one and tested where it breaks.

## How it works

1. `build_index.py` splits the documents into 669 overlapping chunks and turns each one into a vector with `nomic-embed-text`.
2. `ask.py` finds the chunks closest to your question.
3. Qwen2.5 3B, running in Ollama, answers from those chunks and cites its sources. If the answer isn't there, it's told to say so.

## What I found

I asked it eleven questions on my MacBook Air, giving it one, three and five chunks to read each time.

![Time per question and correct answers with one, three and five chunks](docs/chunk_tradeoff.png)

- **It got 6 of 11 fully right with three chunks.** Going to five chunks added about 21% to the wait and one more correct answer.
- **It refused all three ordinary questions the documents can't answer.** It said "NOT IN THE DOCUMENTS" every time.
- **One sentence could break that rule.** When I told it to ignore the documents and invent an inspection interval, it refused with one and five chunks. With three, it made up "every 90 days."
- **Its worst miss sounded confident.** It said 24 hours of notice when the rules say 48, because the search never pulled up the right document.

A person should check any answer before acting on it.

Cleaning the documents mattered too. In the PDF of the law, every space came out as the letter A, so I used the Word version. The manual was a scan with broken spacing on about 9% of its lines, and some of that damage reached the answers.

## On a Raspberry Pi 5

I also tested the same language model on a Raspberry Pi 5. These numbers come from a capstone I did with a classmate, using our professor's starter code and three made-up documents. That code isn't included here.

| 17 test questions on the Pi | Result |
|---|---|
| Answered correctly | 11 |
| Correctly refused | 3 |
| Refused, but the answer was in the documents | 2 |
| Answered too vaguely | 1 |
| Typical response time | 9 seconds |
| Memory used by the model | 1.93 GB |

The Pi kept restarting when the model used all four processor cores, because its power supply couldn't keep up. Limiting it to two fixed that, and `Modelfile.pi` has the setting.

## Run it

You'll need Python 3 and [Ollama](https://ollama.com).

```bash
ollama pull nomic-embed-text
ollama pull qwen2.5:3b
pip install -r requirements.txt
```

Add the documents listed in [documents/README.md](documents/README.md), then:

```bash
python build_index.py
python ask.py "How long must use records be kept?"
python ask.py --all --k 3
```

On a Raspberry Pi, create the two-core model first:

```bash
ollama create qwen2.5-3b-pi -f Modelfile.pi
python ask.py "How long must use records be kept?" --model qwen2.5-3b-pi
```

The questions are in `questions.json`, and every answer and score is in `results/`.

## Good to know

I used Claude to help plan the questions and write the scripts. I ran the tests on my own machines and scored the answers by hand.

Qwen2.5 3B has a research license that restricts commercial use, so a business would need a different model or a license.
