# Private-order OvercookedV2 pilot

This is an ingredient-choice experiment on the JaxMARL cramped_room_v2 layout. It is not a standard full-policy Overcooked score. The sender observes the order and sends a fixed unique symbol, then follows the same plating and delivery script for every order. The listener sees the symbol, ingredient count and decision index, never the recipe indicator. It picks one of two ingredients three times. Movement, cooking and delivery are scripted.

The simulator executes every combination of eight action sequences and four orders. The check compares positions, inventories and dynamic grid contents across orders and verifies that the native sparse delivery reward divided by 20 is one only for the matching order. Training reuses this exact outcome table, with one transition per ingredient decision. The physical trajectory is independent of the private order given the actions. Every completed sequence delivers a valid dish, unlike a task with failed navigation.

Each of 32 matched seeds uses tabular Q-learning with 400 updates, 16 new episodes per update, a 512-episode FIFO replay buffer and 128 sampled episodes per update. Exploration decays from 1 to 0.1. Standard HER keeps the original symbol when the reward order is replaced by the delivered dish. CHR replaces the symbol too. The primary comparison uses a relabel probability of 0.8. Higher rates are exploratory stress tests added after observing the primary results.

Evaluation enumerates all four original orders under greedy play. The independent-message control averages all 16 order and symbol pairs. It is exactly 25% by construction. Constant counts seeds that produce one dish across all messages. Chance performance alone does not establish message blindness. The per-seed response matrix and number of distinct dishes distinguish constant behavior from incorrect decoding. These are in-layout results without held-out partners or layouts.

On Tillicum, place the scripts in the same directory as the JaxMARL checkout. Run the second job after the first succeeds.

```bash
git clone https://github.com/FLAIROx/JaxMARL.git
git -C JaxMARL checkout 3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f
sbatch run.sh
sbatch fit.sh
```
