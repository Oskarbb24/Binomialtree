import numpy as np


def get_delta_t(T:float, N:int) -> float:
    dt = T / N
    return(dt)

def get_u(sigma:float, dt:float) -> float:
    u = np.exp(sigma * np.sqrt(dt))
    return(u)

def get_d(sigma:float, dt:float) -> float:
    d = np.exp(-sigma * np.sqrt(dt))
    return(d)

def get_q(r:float, dt:float, d:float, u:float) -> float:
    q = (np.exp(r * dt) - d) / (u - d)
    return(q)

def Forward_Pass(N:int, S0:float, u:float, d:float) -> list[float]:
    price = [S0 * (u ** k) * (d ** (N - k)) for k in range(N + 1)]
    return(price)
        
def get_payoff(K:float, price:list[float], opt_type:str) -> list[float]:
    if opt_type not in ('Call', 'Put'):
        raise ValueError('invalid option type (expected Call or Put)!')
    
    call_opt = opt_type == 'Call'
    opt_payoff = [max(p - K, 0) if call_opt else max(K - p, 0) for p in price]
    
    return(opt_payoff)

def backward_induction(opt_payoff:list[float], S0:float, d:float, u:float, N:int, q:float, r:float, dt:float, K:float, opt_type:str) -> float:
    if opt_type not in ('Call', 'Put'):
        raise ValueError('invalid option type (expected Call or Put)!')

    call_opt = opt_type == 'Call'
   
    v = opt_payoff.copy()
    exponent = np.exp(-r * dt)
    for i in range(N - 1, -1, -1):
        for j in range(i + 1):
            v_hold = exponent * (q * v[j + 1] + (1 - q) * v[j])
            S_ij = (S0 * (u ** j)) * (d ** (i - j))
            v_exercise = max(S_ij - K, 0.0) if call_opt else max(K - S_ij, 0.0)
            v[j] = max(v_hold, v_exercise)

    return(v[0])

def main():
    S0 = 469.56
    K = 485
    T = 31 / 365
    N = 1000
    dt = get_delta_t(T, N)
    sigma = 0.579
    u = get_u(sigma, dt)
    d = get_d(sigma, dt)
    r = 0.0379
    q = get_q(r, dt, d, u)
    price = Forward_Pass(N, S0, u, d)
    opt_type = 'Call'
    opt_payoff = get_payoff(K, price, opt_type)

    opt_price = backward_induction(opt_payoff, S0, d, u, N, q, r, dt, K, opt_type)
    print(f'Contract Details: Current price: {S0} \nStrike price: {K} \nTime to maturity: {T:.2f} years \nVolatility: {sigma} \nrisk free rate: {r}')
    print(f'Option price: {opt_price}')

if __name__ == '__main__':
    main()