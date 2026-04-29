using LinearAlgebra
using Statistics
using Random
using DataFrames
using CSV

n_runs = 3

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


# QUESTÃO 2)

function tridiagonal(n)

    a = collect(1:n-1)
    c = collect(1:n-1)

    b = zeros(n)
    b[1] = 2

    for i in 2:n
        b[i] = abs(a[i-1]) + abs(c[i-1]) + 1
    end

    A = diagm(0 => b) + diagm(-1 => a) + diagm(1 => c)

    return A
end

function is_tridiagonal(A)

    m, n = size(A)
    
    if m != n
        error("Matriz tridiagonal tem que ser quadrada")
    end

    for i=1:m
        for j=1:n
            if abs(i-j) > 1 && A[i,j] !=0
                return 0
            end
        end
    end

    return 1

end

function solve_tridiag_1(A,b)

    A = copy(A)
    b = Float64.(b)

    m, n = size(A)

    if is_tridiagonal(A) == 0
        error("Apenas matrizes tridiagonais")
    end
    
    # eliminação inferior
    for i=1:m-1
        piv = A[i,i]

        for j=i+1:m
            coef = A[j,i] / piv

            for l=1:n
                A[j,l] = A[j,l] - coef*A[i,l]
            end

            b[j] = b[j] - coef*b[i]
        end
    end
    
    x = zeros(Float64,m)
    
    # back substitution
    for i=m:-1:1

        soma = 0.0

        for j=i+1:m
            soma += A[i,j]*x[j]
        end

        x[i] = (b[i] - soma)/A[i,i]

    end

    return x
end


function solve_tridiag_2(A,b)

    A = copy(A)
    b = Float64.(b)

    m, n = size(A)

    if is_tridiagonal(A) == 0
        error("Apenas matrizes tridiagonais")
    end
    
    # eliminação inferior
    for i=1:m-1
        piv = A[i,i]

        @views for j=i+1:m
            coef = A[j,i] / piv

            A[j,:] = A[j,:] - coef*A[i,:]

            b[j] = b[j] - coef*b[i]
        end
    end
    
    x = zeros(Float64,m)
    
    # back substitution
    for i=m:-1:1

        soma = sum(view(A,i,i+1:m) .* view(x,i+1:m))

        x[i] = (b[i] - soma)/A[i,i]

    end

    return x
end

function solve_tridiag_3(A,b)
    A = copy(A)
    b = Float64.(b)

    m, n = size(A)

    if is_tridiagonal(A) == 0
        error("Apenas matrizes tridiagonais")
    end

    # pegar as 3 diagonais
    diag = zeros(Float64, m)
    diag_sup = zeros(Float64, m-1)
    diag_inf = zeros(Float64, m-1)

    for i in 1:m
        diag[i] = A[i,i]
    
        if i > 1
            diag_inf[i-1] = A[i,i-1]
        end
    
        if i < m
            diag_sup[i] = A[i,i+1]
        end
    end

    # eliminacao inferior
    for i in 2:m
        piv = diag[i-1]
        coef = diag_inf[i-1] / piv

        diag[i] = diag[i] - coef*diag_sup[i-1]
        b[i] = b[i] - coef*b[i-1]
    end

    x = zeros(Float64, m)

    # back substitution
    x[m] = b[m] / diag[m]

    for ii=0:m-2
        i = m-1 - ii
        x[i] = (b[i] - diag_sup[i] * x[i+1]) / diag[i]
    end 
    
    return x

end

function solve_tridiag_native(A,b)
    return A\b 
end

function driver_questao_2(; i_have_time=false)

    global n_runs

    if i_have_time
        n_runs = 5
        sizes = [2,4,8,16,32,64,128,256,512,1024]
    else
        sizes = 100:20:600
    end

    results = []

    for n in sizes

        A = tridiagonal(n)
        b = rand(n)

        t1_mean, t1_std, x1 = tempo_execucao(solve_tridiag_1, A, b)
        err1 = norm(A*x1 - b)

        t2_mean, t2_std, x2 = tempo_execucao(solve_tridiag_2, A, b)
        err2 = norm(A*x2 - b)

        t3_mean, t3_std, x3 = tempo_execucao(solve_tridiag_3, A, b)
        err3 = norm(A*x3 - b)

        t4_mean, t4_std, x4 = tempo_execucao(solve_tridiag_native, A, b)
        err4 = norm(A*x4 - b)

        push!(results, (
            n=n,
            t1_mean=t1_mean,
            t1_std=t1_std,
            t2_mean=t2_mean,
            t2_std=t2_std,
            t3_mean=t3_mean,
            t3_std=t3_std,
            t4_mean=t4_mean,
            t4_std=t4_std,
            err1=err1,
            err2=err2,
            err3=err3,
            err_np=err4,
            n_runs=n_runs
        ))

        println(DataFrame([results[end]]))
    end

    randint = rand(10000:100000)

    df = DataFrame(results)

    CSV.write("benchmark_tridiag_$randint.csv", df)

    println("Resultados salvos.")

    n_runs = 3

    return df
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

    println("\nQuestão 2")
    driver_questao_2(i_have_time=i_have_time)

    println("\nTempo total: $(time()-start)s")
end

main()