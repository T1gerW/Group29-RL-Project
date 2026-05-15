import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
import random

from IPython.display import display, clear_output


# =====================================================================
# Core Game Logic
# =====================================================================

# Constant tuple, completely immutable
DECK = ('A', '2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K')

def _card_value(card: str) -> int:
    """Returns the game value of a card."""
    if card in ('J', 'Q', 'K'):
        return 10
    elif card == 'A':
        return 1
    else:
        return int(card)

def draw_card() -> str:
    """We assume an infinite deck."""
    return random.choice(DECK)

def calculate_score(hand: tuple) -> tuple[int, bool]:
    """Computes score and usable ace status."""
    score = sum(_card_value(card) for card in hand)
    has_usable_ace = False
    
    if 'A' in hand and score + 10 <= 21:
        score += 10
        has_usable_ace = True
        
    return score, has_usable_ace

def get_observation(player_hand: tuple, dealer_hand: tuple) -> tuple:
    """Generates the state representation."""
    player_score, usable_ace = calculate_score(player_hand)
    dealer_showing = _card_value(dealer_hand[0]) if dealer_hand else 0
    return (player_score, dealer_showing, usable_ace)

def reset_game() -> tuple[dict, tuple, dict]:
    """
    Returns: (initial_game_state, observation, info)
    We keep the raw hands in a dictionary to pass between steps.
    """
    initial_state = {
        'player_hand': (draw_card(), draw_card()),
        'dealer_hand': (draw_card(), draw_card())
    }
    obs = get_observation(initial_state['player_hand'], initial_state['dealer_hand'])
    return initial_state, obs, {}

def _play_dealer_turn(dealer_hand: tuple) -> tuple:
    """Helper function to resolve the dealer's hand."""
    score, _ = calculate_score(dealer_hand)
    # Recursively or iteratively build the new hand
    while score < 17:
        dealer_hand = dealer_hand + (draw_card(),)
        score, _ = calculate_score(dealer_hand)
    return dealer_hand

def step(state: dict, action: int) -> tuple[dict, tuple, float, bool, bool]:
    """
    Takes the current game state and an action.
    Returns: (new_state, observation, reward, terminated, truncated)
    Does NOT mutate the original state.
    """
    player_hand = state['player_hand']
    dealer_hand = state['dealer_hand']
    
    if action == 1:  # Hit
        # Create a new tuple for the hand instead of appending
        new_player_hand = player_hand + (draw_card(),)
        score, _ = calculate_score(new_player_hand)
        
        new_state = {'player_hand': new_player_hand, 'dealer_hand': dealer_hand}
        obs = get_observation(new_player_hand, dealer_hand)
        
        if score > 21:  # Bust
            return new_state, obs, -1.0, True, False
            
        return new_state, obs, 0.0, False, False
        
    else:  # Stand
        new_dealer_hand = _play_dealer_turn(dealer_hand)
        new_state = {'player_hand': player_hand, 'dealer_hand': new_dealer_hand}
        obs = get_observation(player_hand, new_dealer_hand)
        
        player_score, _ = calculate_score(player_hand)
        dealer_score, _ = calculate_score(new_dealer_hand)
        
        if dealer_score > 21 or player_score > dealer_score:
            reward = 1.0  # Player wins
        elif player_score < dealer_score:
            reward = -1.0 # Dealer wins
        else:
            reward = 0.0  # Push
            
        return new_state, obs, reward, True, False


# =====================================================================
# Jupyter Notebook Tools
# =====================================================================
def evaluate_agent_win_rate(policy, num_games=1000):
    """
    Evaluates a trained policy over a specified number of games.
    """
    wins = 0
    losses = 0
    draws = 0

    for _ in range(num_games):
        game_state, obs, _ = reset_game()
        done = False

        while not done:
            # Query the trained policy. If the state is entirely new, 
            # defaultdict(int) conveniently defaults to 0 (Stand).
            action = policy[obs] 
            
            # Take the step in the environment
            game_state, obs, reward, terminated, truncated = step(game_state, action)
            done = terminated or truncated

        # Tally the final rewards
        if reward == 1.0:
            wins += 1
        elif reward == -1.0:
            losses += 1
        else:
            draws += 1
    
    print("\n--- Simulation Results ---")
    print(f"Total Games Played : {num_games}")
    print(f"Wins               : {wins}")
    print(f"Losses             : {losses}")
    print(f"Draws (Pushes)     : {draws}")
    print("--------------------------\n")


def plot_surface(V, ax, title, usable_ace):
    # Create grid for player sum (12-21) and dealer showing (1-10)
    x = np.arange(1, 11)  # Dealer showing
    y = np.arange(12, 22)  # Player sum
    X, Y = np.meshgrid(x, y)
    Z = np.zeros_like(X, dtype=float)
    
    # Populate Z with value estimates
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            # State representation: (player_sum, dealer_showing, usable_ace)
            state = (Y[i, j], X[i, j], usable_ace)
            Z[i, j] = V[state] if state in V else 0

    ax.plot_surface(X, Y, Z, rstride=1, cstride=1, cmap='viridis', edgecolor='k', alpha=0.8)
    ax.set_title(title)
    ax.set_xlabel('Dealer showing')
    ax.set_ylabel('Player sum')
    ax.text2D(
        1.18, 0.5, "Value", transform=ax.transAxes,
        fontsize=plt.rcParams["axes.labelsize"],
        rotation=-90, va="center", ha="center",
    )
    ax.set_zlim([-1, 1])
    ax.set_box_aspect(aspect=(1, 1, 0.4))
    ax.set_xticks(np.arange(1, 11, 2))
    ax.set_xticklabels(['A', '3', '5', '7', '9'])
    ax.set_yticks(np.arange(12, 22, 2))
    ax.view_init(elev=20, azim=-45)


def plot_policy(policy, ax, title, usable_ace):
    x = np.arange(1, 11)  # Dealer showing
    y = np.arange(11, 22) # Player sum
    X, Y = np.meshgrid(x, y)
    Z = np.zeros_like(X, dtype=int)
    
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            state = (Y[i, j], X[i, j], usable_ace)
            # Default to hit (1) if a specific state somehow wasn't visited
            Z[i, j] = policy.get(state, 1)

    cmap = plt.cm.get_cmap('coolwarm', 2)
    cax = ax.imshow(Z, origin='lower', extent=[0.5, 10.5, 10.5, 21.5], cmap=cmap, aspect='auto')
    ax.set_title(title)
    ax.set_xlabel('Dealer showing')
    ax.set_ylabel('Player sum')
    ax.set_xticks(np.arange(1, 11))
    ax.set_xticklabels(['A', '2', '3', '4', '5', '6', '7', '8', '9', '10'])
    ax.set_yticks(np.arange(11, 22))
    
    cbar = plt.colorbar(cax, ax=ax, ticks=[0.25, 0.75])
    cbar.ax.set_yticklabels(['Stick', 'Hit'])


def plot_importance_sampling(mse_ois, mse_wis, num_episodes):
    plt.figure(figsize=(10, 6))

    # We plot starting from episode 1 to avoid log(0) issues
    x_axis = np.arange(1, num_episodes + 1)

    plt.plot(x_axis, mse_ois, label='Ordinary importance sampling', color='green', alpha=0.6)
    plt.plot(x_axis, mse_wis, label='Weighted importance sampling', color='red', alpha=0.8)

    plt.xscale('log')
    plt.xlabel('Episodes (log scale)', fontsize=12)
    plt.ylabel('Mean\nsquare\nerror\n(average over\n100 runs)', fontsize=12, rotation=0, labelpad=40, va='center')

    plt.ylim([0, 5])
    plt.xlim([1, num_episodes])
    plt.xticks([1, 10, 100, 1000, 10000], ['1', '10', '100', '1000', '10,000'])

    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.legend(frameon=False, loc='upper left', bbox_to_anchor=(0.15, 0.85))
    # plt.tight_layout()
    plt.show()


def play_interactive_blackjack_against_agent(policy, num_games=None):
    """
    Renders an interactive UI where the human plays alongside a trained agent.
    Both start with the exact same initial cards, and play against the exact
    same predetermined sequence of remaining cards.
    """
    app_state = {
        'human_game': None, 'agent_game': None, 'agent_obs': None,
        'human_done': True, 'agent_done': True,
        'games_played': 0, 'human_wins': 0, 'agent_wins': 0,
        'human_rng_state': None, 'agent_rng_state': None,
        'human_history': [], 'agent_history': []
    }
    
    out_dealer = widgets.HTML(layout=widgets.Layout(width='100%'))
    out_human = widgets.HTML(layout=widgets.Layout(width='50%'))
    out_agent = widgets.HTML(layout=widgets.Layout(width='50%'))
    
    btn_hit = widgets.Button(description="Hit", button_style='info')
    btn_stand = widgets.Button(description="Stand", button_style='warning')
    btn_reset = widgets.Button(description="New Game", button_style='success')

    def update_displays(human_msg="", agent_msg="", agent_action=None):
        if app_state['human_game'] is not None:
            h_d_hand = app_state['human_game']['dealer_hand']
            a_d_hand = app_state['agent_game']['dealer_hand']
            h_done = app_state['human_done']
            a_done = app_state['agent_done']
            
            html_str = "<div style='text-align: center; width: 100%; border-bottom: 2px solid #ccc; padding-bottom: 15px; margin-bottom: 15px;'>"
            html_str += "<h3>🃏 --- Dealer's Hand --- 🃏</h3>"
            
            if not (h_done and a_done):
                html_str += f"<p style='font-size: 16px;'><b>{h_d_hand[0]}, ?</b></p>"
            else:
                if h_d_hand == a_d_hand:
                    html_str += f"<p style='font-size: 16px;'><b>{', '.join(h_d_hand)}</b></p>"
                else:
                    html_str += f"<p style='font-size: 15px;'><b>Against Human:</b> {', '.join(h_d_hand)}</p>"
                    html_str += f"<p style='font-size: 15px;'><b>Against Agent:</b> {', '.join(a_d_hand)}</p>"
            
            html_str += "</div>"
            out_dealer.value = html_str

        if app_state['human_game'] is not None:
            p_hand = app_state['human_game']['player_hand']
            player_score, p_usable_ace = calculate_score(p_hand)
            
            html_str_h = "<div style='text-align: center; width: 100%; padding: 10px;'>"
            html_str_h += "<h3>🙋 --- Human Player --- 🙋</h3>"
            
            html_str_h += f"<p style='font-size: 15px;'><b>Player's Hand:</b> {', '.join(p_hand)}</p>"
            
            played = app_state['games_played']
            wins = app_state['human_wins']
            win_rate = (wins / played * 100) if played > 0 else 0.0
            
            if num_games is None:
                html_str_h += f"<p style='font-size: 14px;'>Games Played: {played} | Win Rate: {win_rate:.1f}%</p>"
            else:
                html_str_h += f"<p style='font-size: 14px;'>Games Played: {played}/{num_games} | Win Rate: {win_rate:.1f}%</p>"
                
            if human_msg:
                html_str_h += f"<p style='font-size: 15px; margin-top: 10px;'><b>{human_msg}</b></p>"
                
            html_str_h += "</div>"
            out_human.value = html_str_h
        else:
            out_human.value = ""

        if app_state['agent_game'] is not None:
            p_hand = app_state['agent_game']['player_hand']
            player_score, p_usable_ace = calculate_score(p_hand)
            
            html_str_a = "<div style='text-align: center; width: 100%; padding: 10px;'>"
            html_str_a += "<h3>🤖 --- Agent Player --- 🤖</h3>"
            
            html_str_a += f"<p style='font-size: 15px;'><b>Agent's Hand:</b> {', '.join(p_hand)}</p>"
            
            played = app_state['games_played']
            wins = app_state['agent_wins']
            win_rate = (wins / played * 100) if played > 0 else 0.0
            
            if num_games is None:
                html_str_a += f"<p style='font-size: 14px;'>Games Played: {played} | Win Rate: {win_rate:.1f}%</p>"
            else:
                html_str_a += f"<p style='font-size: 14px;'>Games Played: {played}/{num_games} | Win Rate: {win_rate:.1f}%</p>"
                
            if agent_msg:
                html_str_a += f"<p style='font-size: 15px; margin-top: 10px;'><b>{agent_msg}</b></p>"
                
            html_str_a += "</div>"
            out_agent.value = html_str_a
        else:
            out_agent.value = ""

    def agent_step():
        if app_state['agent_done']:
            return None, app_state.get('agent_msg', "")
            
        action = policy[app_state['agent_obs']]
        curr_game = app_state['agent_game']
        d_hand = curr_game['dealer_hand']
        p_hand = curr_game['player_hand']
        p_score, _ = calculate_score(p_hand)
        d_score, _ = calculate_score((d_hand[0],))
        action_str = "Hit" if action == 1 else "Stand"
        move_log = f"(Dealer Score: {d_score} | Player Score: {p_score} => {action_str})"
        app_state['agent_history'].append(move_log)
        
        old_rng_state = random.getstate()
        random.setstate(app_state['agent_rng_state'])
        new_state, new_obs, reward, terminated, truncated = step(app_state['agent_game'], action)
        app_state['agent_rng_state'] = random.getstate()
        random.setstate(old_rng_state)
        
        app_state['agent_game'] = new_state
        app_state['agent_obs'] = new_obs
        
        if terminated or truncated:
            app_state['agent_done'] = True
            if reward == 1.0:
                app_state['agent_wins'] += 1
                msg = "🎉 Agent Wins!"
            elif reward == -1.0:
                if action == 1:
                    msg = "💥 Agent Busted! Dealer Wins."
                else:
                    msg = "💸 Dealer Wins!"
            else:
                msg = "🤝 It's a Tie (Push)."
            app_state['agent_msg'] = msg
            return action, msg
        else:
            return action, ""

    def finalize_turn(human_msg):
        agent_action = None
        agent_msg = ""
        
        if app_state['human_done']:
            while not app_state['agent_done']:
                agent_action, agent_msg = agent_step()
                
        if app_state['human_done'] and app_state['agent_done']:
            app_state['games_played'] += 1
            
            if num_games is not None and app_state['games_played'] >= num_games:
                human_msg += " Max games reached!"
                agent_msg += " Max games reached!"
                btn_reset.disabled = True
            else:
                btn_reset.disabled = False
            btn_hit.disabled = True
            btn_stand.disabled = True
            
        update_displays(human_msg=human_msg, agent_msg=agent_msg, agent_action=agent_action)

    def on_hit(_):
        if not app_state['human_done']:
            curr_game = app_state['human_game']
            d_hand = curr_game['dealer_hand']
            p_hand = curr_game['player_hand']
            p_score, _ = calculate_score(p_hand)
            d_score, _ = calculate_score((d_hand[0],))
            move_log = f"(Dealer Score: {d_score} | Player Score: {p_score} => Hit)"
            app_state['human_history'].append(move_log)
            
            old_rng_state = random.getstate()
            random.setstate(app_state['human_rng_state'])
            new_state, obs, reward, terminated, truncated = step(app_state['human_game'], 1)
            app_state['human_rng_state'] = random.getstate()
            random.setstate(old_rng_state)
            
            app_state['human_game'] = new_state
            
            if terminated or truncated:
                app_state['human_done'] = True
                if reward == 1.0:
                    app_state['human_wins'] += 1
                msg = "💥 You Busted! Dealer Wins." if reward == -1.0 else "Game Over."
            else:
                msg = ""
                
            finalize_turn(human_msg=msg)

    def on_stand(_):
        if not app_state['human_done']:
            curr_game = app_state['human_game']
            d_hand = curr_game['dealer_hand']
            p_hand = curr_game['player_hand']
            p_score, _ = calculate_score(p_hand)
            d_score, _ = calculate_score((d_hand[0],))
            move_log = f"(Dealer Score: {d_score} | Player Score: {p_score} => Stand)"
            app_state['human_history'].append(move_log)
            
            old_rng_state = random.getstate()
            random.setstate(app_state['human_rng_state'])
            new_state, obs, reward, terminated, truncated = step(app_state['human_game'], 0)
            app_state['human_rng_state'] = random.getstate()
            random.setstate(old_rng_state)
            
            app_state['human_game'] = new_state
            
            app_state['human_done'] = True
            if reward == 1.0:
                app_state['human_wins'] += 1
                msg = "🎉 You Win!"
            elif reward == -1.0:
                msg = "💸 Dealer Wins!"
            else:
                msg = "🤝 It's a Tie (Push)."
                
            finalize_turn(human_msg=msg)

    def on_reset(_):
        if num_games is not None and app_state['games_played'] >= num_games:
            btn_hit.disabled = True
            btn_stand.disabled = True
            btn_reset.disabled = True
            update_displays("Max games reached!", "Max games reached!")
            return
            
        game_seed = random.random()
        old_rng_state = random.getstate()
        
        random.seed(game_seed)
        initial_state, _, _ = reset_game()
        app_state['human_rng_state'] = random.getstate()
        
        random.seed(game_seed)
        initial_state_agent, obs_agent, _ = reset_game()
        app_state['agent_rng_state'] = random.getstate()
        
        random.setstate(old_rng_state)
        
        app_state['human_game'] = {'player_hand': initial_state['player_hand'], 'dealer_hand': initial_state['dealer_hand']}
        app_state['agent_game'] = {'player_hand': initial_state_agent['player_hand'], 'dealer_hand': initial_state_agent['dealer_hand']}
        app_state['agent_obs'] = obs_agent
        app_state['human_done'] = False
        app_state['agent_done'] = False
        app_state['human_history'] = []
        app_state['agent_history'] = []
        
        btn_hit.disabled = False
        btn_stand.disabled = False
        btn_reset.disabled = True
        
        update_displays("New game started. Good luck!", "Ready.")

    btn_hit.on_click(on_hit)
    btn_stand.on_click(on_stand)
    btn_reset.on_click(on_reset)

    display(widgets.HBox([btn_reset, btn_stand, btn_hit], layout=widgets.Layout(justify_content='center', margin='0 0 15px 0')))
    display(widgets.HBox([out_dealer], layout=widgets.Layout(justify_content='center')))
    display(widgets.HBox([out_human, out_agent], layout=widgets.Layout(justify_content='center')))
    on_reset(None)
