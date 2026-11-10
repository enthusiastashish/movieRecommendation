Movie Taste Model --- Annotation Guidelines
Version: 1.0
Purpose: Create consistent, interpretable labels for the Movie Taste
Model.
1. What annotators are scoring
Score the movie itself, not whether you personally liked it, whether
it is considered a good film, or whether it belongs to a particular
genre.

Each attribute is scored independently from 0.0 to 1.0:
- 0.0 = absent or extremely low
- 0.2 = very low
- 0.4 = low
- 0.5 = moderate
- 0.6 = moderately high
- 0.8 = high
- 1.0 = extremely high
Intermediate values are allowed when evidence supports them. Avoid false
precision; one decimal place is usually sufficient.

Important: A score of 0.0 means the attribute was assessed and is
essentially absent. A blank value means it was not assessed or there is
insufficient evidence. Never convert missing values to zero.
2. The 12 attributes
  Attribute / CSV column    What to assess          What not to confuse it
with
  Suspense (suspense)     How strongly the film   Mystery: a film can
creates tension,        have a puzzle without
anticipation or         sustained tension.
uncertainty about what
happens next.           

  Plot complexity           How intricate the story Confusion caused by
(complexity)            structure is: multiple  poor storytelling.
threads, layered
motives, non-linear
events or complicated
causal relationships.   

  Pacing (pacing)         How quickly the         Overall quality or
narrative progresses    runtime alone.
and how frequently
meaningful developments
occur. High =
brisk/rapid; low =
deliberate/slow.        

  Emotional intensity       Strength and            Darkness: a
(emotional_intensity)   persistence of          light-hearted film can
emotional stakes and    still be emotionally
feelings such as grief, intense.
fear, joy, heartbreak
or anger.               

  Humor (humor)           How much comedy or      Whether the film is
humorous material is    entertaining.
present and how central
it is to the viewing
experience.             

  Romance (romance)       How prominent romantic  General affection,
relationships,          friendship or family
attraction or love are  bonds.
in the story.           

  Action intensity          Amount and intensity of Violence: action can be
(action)                physical action, such   non-violent, and
as fights, chases,      violence can occur
stunts, battles or      without action
combat.                 sequences.

  Violence (violence)     Prominence and severity Action: a chase can be
of physical harm,       intense without
brutality, injury or    depicting violence.
killing depicted or
strongly implied.       

  Realism (realism)       How grounded the story, Whether the film is
characters and events   based on a true story.
are in plausible
everyday or social
reality.                

  Character depth           How developed, layered  Number of characters or
(character_depth)       and psychologically or  screen time alone.
morally complex the
important characters
are.                    

  Mystery (mystery)       How central unanswered  Suspense: a mystery can
questions, hidden       be intriguing even when
information,            tension is low.
investigation, secrets
or revelation are to
the story.              
Darkness (darkness)     How bleak, disturbing,  Violence alone: a
grim or unsettling the  violent film can have a
overall tone and        playful tone.
subject matter are.
3. Practical scoring anchors
   Score General interpretation

0.0--0.1 Absent or negligible
0.2--0.3 Very low
0.4--0.5 Low to moderate
0.6--0.7 Moderately high
0.8--0.9 High
     1.0 Extreme or dominant
For attributes where direction matters, use the attribute-specific
meaning. Pacing is a speed scale: a high score means fast-paced, not
"good pacing".
4. Annotation procedure
For each movie:
1. Confirm the exact film, release year and original language. Remakes
   and adaptations must be separate records.
2. Read a reliable synopsis and, where possible, consult reviews or
   other detailed descriptions. A synopsis alone may not reveal pacing,
   humor, violence or character depth accurately.
3. Assess each of the 12 attributes independently.
4. Record a short evidence-based note for unusually high or low scores,
   and whenever the score is uncertain.
5. If there is not enough evidence to assess an attribute, leave it
   blank and explain why in the notes.
6. Record the annotator ID and source/provenance. Do not overwrite
   another annotator's scores.
Do not infer a score solely from a genre label. Not every thriller has
high suspense, and not every comedy has high humor throughout.
5. Distinguishing commonly confused attributes
- Suspense vs. mystery: Suspense measures tension and
  anticipation; mystery measures the importance of unanswered
  questions and hidden information.
- Action vs. violence: Action measures physical set pieces and
  movement; violence measures harm and brutality.
- Emotional intensity vs. darkness: Emotional intensity measures
  strength of feeling; darkness measures bleakness or disturbing tone.
- Complexity vs. mystery: Complexity measures how intricate the
  story is; mystery measures how much the story revolves around
  discovering hidden information.
- Pacing vs. action: Pacing measures narrative speed; a quiet film
  can move quickly, and an action film can have a slow narrative.
- Realism vs. seriousness: Realism measures grounded plausibility;
  a serious film can still be fantastical.
6. Evidence and confidence
A score should be based on evidence about the film, not personal
preference.

Recommended evidence hierarchy:
1. The film itself, if the annotator has watched it.
2. Detailed, reputable reviews and critical analysis.
3. Reliable plot summaries and official descriptions.
4. Genre tags and short marketing descriptions, used only as weak
   supporting evidence.
If annotation is based only on a synopsis, mark it as provisional.
Do not claim that a synopsis provides strong evidence for every
attribute.

Suggested annotation metadata:
- annotator_id: stable identifier for the annotator.
- annotation_source: for example full_film, review_assisted, or
  synopsis_assisted.
- annotation_notes: concise reason for important judgments or
  uncertainty.
- label_status: for example provisional or human_reviewed.
These can be added as columns to movie_labels.csv. Preserve the
original source and annotator records.
7. Multiple annotators and disagreement
For a subset of films, ask at least two annotators to score the same
movies independently, without seeing each other's scores.

Compare their scores attribute by attribute. Review large disagreements
and clarify the rubric before averaging or combining labels. Do not
assume an average is automatically correct: disagreement may reveal an
ambiguous definition or insufficient evidence.

Keep individual annotator rows. If an agreed consensus score is created
later, store it separately and retain the original scores.
8. Dataset quality checks before model training
Before training:
- Confirm every movie_id in the labels file exists in the movie
  metadata file.
- Confirm scores are numeric and between 0 and 1.
- Check for duplicate movie/annotator pairs.
- Check missing values; do not silently replace them with zero.
- Inspect attribute distributions for suspicious clustering or
  repeated default scores.
- Check representation across languages, genres and film styles.
- Keep a record of which labels are provisional and which have been
  reviewed.
9. Important limitations
These attributes are subjective editorial judgments, not objective
physical measurements. The goal is to make them consistent and
useful, not to pretend that a single exact score is universally
correct.

The initial 26 research-assisted labels in this project are provisional
examples. They should be reviewed against this rubric and, where
possible, independently annotated before being treated as trusted
training targets.

A model trained on labels will learn patterns in those labels. If the
labels are biased, inconsistent or weakly supported, model predictions
will inherit those problems.
Annotation principle: Score what the film demonstrates, record what
evidence supports the score, and leave an attribute unscored when the
evidence is insufficient.