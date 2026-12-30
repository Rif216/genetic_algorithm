import streamlit as st
import random
import pandas as pd

st.set_page_config(
    page_title="Genetic Algorithm",
    layout="wide"
)

BITS_PER_VAR = 8
L = BITS_PER_VAR * 2

# FITNESS FUNCTION
def get_xy(chrom):
    x = int("".join(map(str, chrom[:BITS_PER_VAR])), 2)
    y = int("".join(map(str, chrom[BITS_PER_VAR:])), 2)
    return x, y

def calculate_error(x, y):
    return (x + 2*y - 7)**2 + (2*x + y - 5)**2

def fitness(chrom):
    x, y = get_xy(chrom)
    return 1 / (1 + calculate_error(x, y))

# INITIAL POPULATION
def create_population(size):
    return [
        [random.randint(0, 1) for _ in range(L)]
        for _ in range(size)
    ]

# ROULETTE-WHEEL 
def selection(population, fits):
    return random.choices(population, weights=fits, k=1)[0].copy()

# CROSSOVER OPERATORS
def crossover(p1, p2, method):
    if method == "One-point":
        a = random.randint(1, L - 1)
        return p1[:a] + p2[a:], p2[:a] + p1[a:]

    elif method == "Two-point":
        a, b = sorted(random.sample(range(1, L), 2))
        return (
            p1[:a] + p2[a:b] + p1[b:],
            p2[:a] + p1[a:b] + p2[b:]
        )

    else:
        c1, c2 = [], []
        for a, b in zip(p1, p2):
            if random.random() < 0.5:
                c1.append(a)
                c2.append(b)
            else:
                c1.append(b)
                c2.append(a)
        return c1, c2

# BIT-FLIP MUTATION
def mutation(chrom, pm):
    return [
        1 - bit if random.random() < pm else bit
        for bit in chrom
    ]

# GENETIC ALGORITHM
def run_ga(pop_size, max_gen, pc, pm, method, elitism):
    population = create_population(pop_size)
    history = []
    best_ever = None
    best_fitness = -1
    best_gen = 0

    for gen in range(max_gen + 1):
        fits = [fitness(chrom) for chrom in population]
        idx = fits.index(max(fits))

        best = population[idx].copy()
        current_fitness = fits[idx]
        x, y = get_xy(best)
        error = calculate_error(x, y)

        if current_fitness > best_fitness:
            best_ever = best.copy()
            best_fitness = current_fitness
            best_gen = gen
        history.append({
            "Generation": gen,
            "Best Fitness": current_fitness,
            "Average Fitness": sum(fits) / pop_size,
            "Best Error": error,
            "x": x,
            "y": y
        })

        # Berhenti hanya saat generasi maksimum tercapai
        if gen == max_gen:
            break

        new_population = []

        if elitism:
            new_population.append(best.copy())

        while len(new_population) < pop_size:
            p1 = selection(population, fits)
            p2 = selection(population, fits)

            if random.random() < pc:
                c1, c2 = crossover(p1, p2, method)
            else:
                c1, c2 = p1.copy(), p2.copy()

            new_population.append(mutation(c1, pm))

            if len(new_population) < pop_size:
                new_population.append(mutation(c2, pm))

        population = new_population

    return history, best_ever, best_gen

# STREAMLIT INTERFACE
st.markdown("Persamaan:")
st.latex(r"(x+2y-7)^2+(2x+y-5)^2")

st.divider()

# SIDEBAR PARAMETERS
st.sidebar.header("GA Parameters")

pop_size = st.sidebar.number_input(
    "Population Size", 10, 500, 100
)

max_gen = st.sidebar.number_input(
    "Maximum Generation", 1, 500, 50
)

pc = st.sidebar.slider(
    "Crossover Probability (Pc)", 0.1, 1.0, 0.7, 0.05
)

pm = st.sidebar.number_input(
    "Mutation Probability (Pm)",
    min_value=0.001,
    max_value=1.0,
    value=1/L,
    format="%.5f"
)

method = st.sidebar.selectbox(
    "Crossover Operator",
    ["One-point", "Two-point", "Uniform"]
)

elitism = st.sidebar.checkbox("Enable Elitism", value=True)

seed = st.sidebar.number_input(
    "Random Seed", 0, 999999, 42
)

run_button = st.sidebar.button(
    "Run Genetic Algorithm",
    type="primary",
    use_container_width=True
)

# RUN GA
if run_button:
    random.seed(seed)

    with st.spinner("Running Genetic Algorithm..."):
        history, best_chrom, best_gen = run_ga(
            int(pop_size),
            int(max_gen),
            pc,
            pm,
            method,
            elitism
        )

    st.session_state["history"] = history
    st.session_state["best_chrom"] = best_chrom
    st.session_state["best_gen"] = best_gen

# DISPLAY RESULTS
if "history" in st.session_state:
    history = st.session_state["history"]
    best_chrom = st.session_state["best_chrom"]

    x, y = get_xy(best_chrom)
    error = calculate_error(x, y)
    best_fit = fitness(best_chrom)

    st.success("Genetic Algorithm completed!")

    st.subheader("Optimization Results")

    col1, col2, col3 = st.columns(3)
    col1.metric("Best X", x)
    col2.metric("Best Y", y)
    col3.metric("Best Fitness", f"{best_fit:.6f}")

    col1, col2 = st.columns(2)
    col1.write(f"**Error:** {error}")
    col2.write(f"**Pertama ditemukan di generasi:** {st.session_state['best_gen']}")

    st.write(
        "**Best Chromosome:**",
        "".join(map(str, best_chrom))
    )

    st.divider()

    st.subheader("Fitness Progress")

    history_df = pd.DataFrame(history).set_index("Generation")
    st.line_chart(history_df[["Best Fitness", "Average Fitness"]])

    with st.expander("View Generation History"):
        st.dataframe(
            pd.DataFrame(history),
            use_container_width=True,
            hide_index=True
        )

    if error == 0:
        st.success("Optimal solution found! Error = 0.")
    else:
        st.info("Best solution found")

else:
    st.info("Set GA parameters and click Run")