using LinearAlgebra
using Statistics
using Random
using DataFrames
using CSV

n_runs = 3

# QUESTÃO 1)

# b)
function tempo_execucao(func, args...; n_runs=n_runs)

    tempos = Float64[]
    result = nothing

    for _ in 1:n_runs
        start = time()
        result = func(args...)
        push!(tempos, time() - start)
    end

    tempo_medio = mean(tempos)
    tempo_std = std(tempos)

    return tempo_medio, tempo_std, result
end

function mat_prod(A,B)
    m,n = size(A)
    k, p = size(B)

    if k != n
        error("Dimensões Incompatíveis")
    end

    if isempty(A) || isempty(B)
        error("Matrizes vazias")
    end

    C = zeros(m, p)

    for i = 1:m
        for j = 1:p
            for l= 1:n
                C[i, j] += A[i, l] * B[l,j]
            end
        end

    end
    return C

end

function mat_prod_dot(A,B)
    m,n = size(A)
    k, p = size(B)

    if k != n
        error("Dimensões Incompatíveis")
    end

    if isempty(A) || isempty(B)
        error("Matrizes vazias")
    end


    C = zeros(m,p)


    @views for i=1:m
        for j=1:p
            C[i,j] = dot(A[i,:], B[:,j])
        end
    end

    return C
end

function mat_prod_native(A,B)
    return A * B
end


function benchmark_matrix(m,n,p,methods)

    results = []

    A = rand(m,n)
    B = rand(n,p)

    for (name, func) in methods

    duration = missing
    std_duration = missing

    try
        duration, std_duration, _ = tempo_execucao(func, A, B)

    catch e
        println("Erro em $name")
        showerror(stdout, e)
        println()
    end

    push!(results, (
        m=m,
        n=n,
        p=p,
        method=name,
        time_sec=duration,
        time_std=std_duration,
        n_run=n_runs
    ))
    end

    return results
end

function driver_questao_1(; i_have_time=false)

    global n_runs

    methods = [
        ("Naive", mat_prod),
        ("Dot", mat_prod_dot),
        ("Native", mat_prod_native)
    ]

    if i_have_time
        n_runs = 5
    end

    all_results = []

    try

        println("\nCaso 1: m=n=p\n")

        square_sizes = [2,4,8,16,32,64,128,256,512,1024]

        for s in square_sizes
            x = benchmark_matrix(s,s,s,methods)
            append!(all_results, x)
            println(DataFrame(x))
        end

        println("\nCaso 2: m >> n\n")

        n_fixo = 64
        p_fixo = 64
        m_values = [128,256,512,1024]

        for m in m_values
            x = benchmark_matrix(m,n_fixo,p_fixo,methods)
            append!(all_results, x)
            println(DataFrame(x))
        end

        println("\nCaso 3: m << n\n")

        m_fixo = 64
        n_values = [128,256,512,1024]

        for n in n_values
            x = benchmark_matrix(m_fixo,n,p_fixo,methods)
            append!(all_results, x)
            println(DataFrame(x))
        end

    catch e
        println("Erro: $e")

    finally

        n_runs = 3

        randint = rand(10000:100000)

        df = DataFrame(all_results)

        CSV.write(" benchmark_matrix_results_$randint.csv", df)

        println("Resultados salvos.")

        return df
    end
end
    






function main()

    i_have_time = false

    if length(ARGS) > 0
        if ARGS[1] == "1"
            i_have_time = true
        elseif ARGS[1] == "0"
            i_have_time = false
        else
            error("Argumento deve ser 0 ou 1")
        end
    end

    println("\nUso: julia ex1.jl 0 ou julia ex1.jl 1\n")
    println("i_have_time = $i_have_time")

    start = time()

    println("\nQuestão 1")
    driver_questao_1(i_have_time=i_have_time)

    println("\nTempo total: $(time()-start)s")
end

main()