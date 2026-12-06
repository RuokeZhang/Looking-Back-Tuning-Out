import json

def prompt_for(reference, baseline, history, number, attempt):
    return f"""You are the scientific proposer in a ten-round reinforcement-learning experiment. Return only the schema. No tools.
Maximize final eight-landmark learned-listener success after 10M environment steps. All runs use CHR and the same eight development seeds. A separate judge confirms the best configuration on 32 unseen seeds after all rounds.
The shared MLP takes velocities, landmark offsets and a message; training reward is sparse. semantic and spatial are auxiliary loss weights (0 to 1) predicting original goal identity and displacement from logged inputs. guide is the training episode probability of a scripted navigator. task_guidance is the probability the scripted navigator targets the original goal, otherwise it goes to an independent uniform landmark. No script or goal is given at evaluation. alternate is the fraction of eligible CHR relabels that substitute an alternative to the reached goal and recompute canonical message and reward. All probabilities in [0,1]. Use meaningful values and a concrete mechanism. Avoid exact duplicates. Focus on variation that reveals what the listener needs, including replay-rule alternatives.
Three-landmark evidence: independent random guidance 0.3 raised 84.7% to 98.7% when both losses were 0.1. May not transfer to eight goals.
Eight-landmark paired development reference and history: {json.dumps([{'settings': reference, 'mean': baseline['mean']}, *history])}.
Round {number}/10. Attempt {attempt+1}. No protected evaluation results are available."""
