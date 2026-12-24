export type Explainer = { title: string; see: string; how: string; why: string }

export const EXPLAINERS = {
  records: {
    title: 'the record grid',
    see: 'Each square is one real, anonymised card transaction. Orange squares are fraud and grey squares are normal. There are {recordCount} of them, and exactly {memberCount} were in the training data, but the grid does not tell you which. “Most exposed” puts the records that leak most first and outlines the top {exposedCount}.',
    how: 'We trained {vulnerabilityModels} models without privacy on different random parts of the data. For each record we took its average [[RMIA]] score in models that trained on it, minus its average in models that did not. That difference is its exposure. Record {recordId} has an exposure of {exposure}, where 1 is the most a record can leak and values near 0 mean no leak. The most exposed fraud records were added to this sample on purpose, so it leaks more than a random sample would.',
    why: 'An average hides the people at risk. Among the most exposed fraud records the attack reaches an [[AUC]] of {worstAucInf} without privacy, where guessing gives 0.5. For those customers the attack usually works.',
  },
  gauge: {
    title: 'the attack gauge',
    see: 'The gauge shows how strongly the attack believes that record {recordId} was in the training data at ε = {epsilon}. It runs from 0% to 100%. The longer tick at the top marks 50%, and anything above it counts as a guess of “in training”. It is a ranking, not a true probability.',
    how: 'This is [[RMIA]], and it runs in your browser. Step 1: the bank’s model gives the correct class of this record a confidence of {targetConfidence}. Step 2: {referenceCount} reference models that never saw the record give {referenceConfidences}. Step 3: their average is adjusted to {marginal}, and the bank’s confidence divided by it is a ratio of {ratio}. Step 4: the same ratio is worked out for {populationCount} other records the bank’s model never trained on. Record {recordId} beats {beaten} of them, so its score is {beaten} / {populationCount} = {attackPercent}. That took {attackMs} ms on your device. The published results use {paperReferences} reference models and {paperPopulation} records, so their scores differ a little.',
    why: 'Knowing that a record was in a bank’s fraud training data can reveal that a person is a customer there, or was involved in a fraud case. On fraud records the full attack reaches an [[AUC]] of {fraudAucSelected} at this setting, where guessing gives 0.5.',
  },
  score: {
    title: 'the fraud score',
    see: 'This is what the bank actually wants from the model: how likely it thinks this transaction is fraud. Near 0% means it looks normal and near 100% means it looks like fraud. Record {recordId} scores {fraudPercent}.',
    how: 'The {featureCount} scaled features of the record go into the model, which runs in your browser as an ONNX file. One forward pass turns them into a single number, and a sigmoid function squeezes that number into the range 0 to 1. The result for this record is {fraudPercent}, and the pass took {scoreMs} ms.',
    why: 'The same number that stops fraud is what the attacker studies. At this setting the model’s fraud detection is {auprcSelected} [[AUPRC]] on data it has not seen.',
  },
  reveal: {
    title: 'Reveal',
    see: 'Press the button to learn whether record {recordId} really was a [[member]] of the training data. A tick on the grid means the attack was right about that record, and a cross means it was wrong. The tally counts the records you have revealed.',
    how: 'We know the truth because we split the data ourselves before training. The attack says “in training” when its score is above 50%. For record {recordId} the score without privacy is {attackPercentInf}, so that is the guess being checked.',
    why: 'A single correct guess proves little, since a coin is right half the time. What matters is being right far more often than chance, and on fraud records the attack’s [[AUC]] is {fraudAucInf} without privacy.',
  },
  dialOff: {
    title: 'the privacy dial',
    see: 'The dial picks how the bank’s model was trained. At ∞ there is no privacy protection. Moving right gives a smaller [[epsilon]], which means stronger privacy. It changes the gauge, the fraud score and the bars below.',
    how: 'At ∞ the model was trained in the ordinary way for {epochs} passes over the data, in batches of {batchSize}. No limit was put on what one record could do, and no noise was added. Move the dial to see the settings of [[DP-SGD]].',
    why: 'Without protection there is no promise at all. Our audit measured that the privacy loss here is at least {auditCorrectedSelected} on average over {seeds} runs, after correcting for {auditSettings} tries.',
  },
  dialOn: {
    title: 'the privacy dial',
    see: 'The dial picks how the bank’s model was trained. You are at ε = {epsilon}. A smaller [[epsilon]] means stronger privacy. It changes the gauge, the fraud score and the bars below.',
    how: 'This model used [[DP-SGD]] for {epochs} passes over the data. In every step, the pull of each single record on the model was cut to a length of at most {clipNorm}. Then random Gaussian noise {noise} times that size was added to the sum. Together this promises that adding or removing one record changes the chance of any outcome by a factor of at most e to the power {epsilon}, which is about {epsilonFactor}. The promise may fail with a probability [[delta]] of {delta}. One gap: the averages used to scale the features were computed without noise, so the promise does not cover them.',
    why: 'Fraud detection drops from {auprcInf} to {auprcSelected} [[AUPRC]], and the attack’s [[AUC]] on fraud drops from {fraudAucInf} to {fraudAucSelected}. That is the trade a bank has to weigh.',
  },
  bars: {
    title: 'the two bars',
    see: 'The orange bar on the left is attack success and the light bar on the right is fraud detection. A good model has a short left bar and a long right bar. The dashed mark is where pure guessing would land.',
    how: 'We allow the attacker to wrongly accuse 1 in 1,000 non-members, then measure how many members it catches. This is the [[TPR at FPR]]. At ε = {epsilon} it catches {tprPercent}, and guessing would catch 0.1%, so it is {timesBetter} times better than guessing. Fraud detection is {auprcSelected} [[AUPRC]]. Both are averages over {seeds} training runs. The audit line is a separate test: {canaries} records were each put into training by a coin flip and the attack had to tell which. It gives a floor for the real privacy loss of {auditBoundSelected}, or {auditCorrectedSelected} after correcting for {auditSettings} tries.',
    why: 'Over all records the attack looks weak even without privacy, because fraud is so rare. A bank that checks only this average would miss the leak on its fraud cases, where the [[AUC]] is {fraudAucInf}.',
  },
  leakTrend: {
    title: 'the attack success chart',
    see: 'The horizontal axis is ε, from no privacy on the left to the strongest on the right. The vertical axis is the share of members the attack catches. The dashed line is guessing at 0.1%. The thin vertical lines show how much results varied between runs. The shaded band is your dial position.',
    how: 'For each ε we trained {seeds} models, attacked every one of them, and took the average [[TPR at FPR]] at 1 false accusation per 1,000. The value at your setting is {tprPercent}, give or take {tprSpread}.',
    why: 'Across all records the line sits close to guessing. That does not make the model safe, because it averages over records that do not leak and a few that do.',
  },
  detectionTrend: {
    title: 'the fraud detection chart',
    see: 'The horizontal axis is ε and the vertical axis is fraud detection, from 0 to 1. Higher is better. The thin vertical lines show how much results varied between runs, and the shaded band is your dial position.',
    how: 'Each model scores transactions it never saw in training, and we work out the [[AUPRC]]. The points are averages over {seeds} runs. At your setting it is {auprcSelected}, give or take {auprcSpread}.',
    why: 'Privacy is not free. Detection falls from {auprcInf} without privacy to {auprcStrongest} at the strongest setting tested, ε = 0.5, which would let much more fraud through.',
  },
  leakage: {
    title: 'the fraud and normal chart',
    see: 'Orange bars are fraud records and grey bars are normal records. Bars start at the dashed line, which is guessing, so a taller bar means more leakage and a bar below the line is worse than guessing. The thin vertical lines show the spread between runs. The buttons switch between two ways of measuring the attack.',
    how: 'We ran [[RMIA]] on every record and scored the two classes separately. Without privacy the [[AUC]] is {fraudAucInf} on fraud and {normalAucInf} on normal records. The second view is the [[TPR at FPR]] at 1 false accusation per 100, where fraud reaches {fraudTprInf}. That view is very noisy because each run has few fraud records.',
    why: 'Fraud records are rare and unusual, so the model partly memorises them. These are also the most sensitive cases. At ε = 10 the fraud [[AUC]] is {fraudAucTen}, which is close to guessing.',
  },
  worst: {
    title: 'the worst-off records',
    see: 'Each bar is the attack’s [[AUC]] on the most exposed fraud records at one privacy setting. The dashed line at 0.5 is guessing. The thin line on each bar shows the spread between the {worstSeeds} test runs.',
    how: 'We picked the {worstShare} most exposed records using some of the training runs, then attacked them in {worstSeeds} other runs, so luck in the picking cannot raise the result. Of those records, {worstRecords} are fraud at ε = ∞. Their [[AUC]] is {worstAucInf} without privacy and {worstAucTen} at ε = 10.',
    why: 'For these customers the average is misleading. The attack is usually right about them without privacy, and close to a coin flip once privacy is on.',
  },
  families: {
    title: 'the model comparison',
    see: 'Each bar is the attack’s [[AUC]] on fraud records for one kind of model, all trained without privacy. The dashed line at 0.5 is guessing. Longer bars leak more. The thin lines show the spread over {seeds} runs.',
    how: 'Each kind of model was attacked with reference models of the same kind, on the same data splits. The neural network scores {familyAucMlp}, tuned XGBoost {familyAucTuned} and deep XGBoost {familyAucDeep}. Their fraud detection is {familyAuprcMlp}, {familyAuprcTuned} and {familyAuprcDeep} [[AUPRC]].',
    why: 'Boosted trees such as XGBoost are widely used for tables of data like this. Here they catch more fraud than the neural network, and they also leak more about it.',
  },
  defences: {
    title: 'the free defences',
    see: 'Each bar is the attack’s [[AUC]] on fraud records when the bank’s neural network returns less detail. The dashed line at 0.5 is guessing. Shorter is better for customers.',
    how: 'We attacked the same models three times. With the full probability the [[AUC]] is {defenceFull}, with two decimals it is {defenceRounded}, and with only the final decision it is {defenceLabel}. The last one uses a different attack, because there is no probability left to study.',
    why: 'These defences cost the bank nothing, because it still decides on the full score inside its own system. They give no guarantee though: a smarter attack could still get through, and only training with privacy limits every attack.',
  },
  game: {
    title: 'the game',
    see: 'You get {gameRounds} records, one at a time. Half were in the training data. You see the class of the record, how confident the bank’s model is, and how confident models are that never saw it. Guess “in” or “out”, then see what the attack said and the truth.',
    how: 'The records are drawn at random from the more exposed ones on each side, so the attack does better here than it would on typical records. The attack’s guess is computed live with [[RMIA]] at ε = ∞. Its guess is “in” when its score is above 50%. A useful hint: if the bank’s model is much more confident than the others, it may have seen the record.',
    why: 'You are doing by eye what the attack does with numbers. It needs no hacking, only normal answers from the model. On all fraud records its [[AUC]] is {fraudAucInf}.',
  },
  outputProbability: {
    title: 'what the API returns',
    see: 'Choose how much detail the bank’s system gives back for each question. The meter shows the attack score for record {recordId} against the chosen model, and the figure beside it is the attack’s [[AUC]] over all fraud records. These results were computed in advance.',
    how: 'The attacker sees a probability of {returnedValue} for this record. The [[RMIA]] steps are the same as in the gauge above, but every probability, including those of the reference models, has the same number of decimals. The score for this record is {outputPercent}. Over all fraud records the [[AUC]] is {outputAuc}, averaged over {seeds} runs.',
    why: 'Returning less detail costs the bank nothing, because its own decision is made on the full score. Compare the settings to see how much it helps for this kind of model.',
  },
  outputLabel: {
    title: 'what the API returns',
    see: 'The attacker now sees only the decision, fraud or normal. The meter shows how stable that decision is for record {recordId}, and the figure beside it is the attack’s [[AUC]] over all fraud records. These results were computed in advance.',
    how: 'This is a [[label-only]] attack. It makes {perturbations} slightly changed copies of the record by adding random noise of size {sigma} to its scaled features, and asks for a decision on each. For this record {keptCount} of {perturbations} copies kept the correct label, which is {outputPercent}. Records from the training data tend to sit further from the decision border, so more copies keep their label. The noise size was chosen on the attacker’s own models. Over all fraud records the [[AUC]] is {outputAuc}.',
    why: 'Hiding the probability costs the bank nothing, but the decision itself can still carry some information. This attack also needs {perturbations} questions per record, which a bank could notice and limit.',
  },
  family: {
    title: 'the model switch',
    see: 'Switch between a neural network and two XGBoost models. The meter, the fraud score and the [[AUC]] change with it. All of these numbers were computed in advance, because the XGBoost models do not run in your browser.',
    how: 'All three were trained on the same transactions without privacy. The selected model gives record {recordId} a fraud score of {familyScore}. On data it has not seen, its fraud detection is {familyAuprc} [[AUPRC]], and the attack’s [[AUC]] on fraud is {familyAuc} when it sees full probabilities.',
    why: 'A bank choosing a model usually compares detection only. Leakage differs too: {familyAucMlp} for the neural network and {familyAucTuned} for tuned XGBoost.',
  },
} as const satisfies Record<string, Explainer>

export type ExplainerId = keyof typeof EXPLAINERS

export const ANATOMY = [
  {
    title: 'Train look-alikes',
    text: 'The attacker trains reference models on similar data. The bank’s records are not in it, so these models show what “never saw this record” looks like.',
  },
  {
    title: 'Ask the bank',
    text: 'The attacker sends a transaction to the bank’s model, like any client would, and writes down how confident the answer is.',
  },
  {
    title: 'Compare',
    text: 'If the bank’s model is much more confident than the look-alikes, something is odd. The attacker also does this for many other records to learn what is normal.',
  },
  {
    title: 'Decide',
    text: 'If the record stands out more than half of the others, the attacker says it was in the training data.',
  },
] as const
