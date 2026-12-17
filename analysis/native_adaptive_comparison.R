# Native authors' CV and fixed-parameter refits, with I/O outside timers.
args <- commandArgs(trailingOnly=TRUE)
root <- normalizePath(args[1]); dest <- normalizePath(args[2])
.libPaths(c(file.path(root,"analysis/outputs/r-library-ilamm"), .libPaths()))
suppressPackageStartupMessages(library(ILAMM))
suppressPackageStartupMessages(library(jsonlite))
cfg <- fromJSON(file.path(root,"analysis/configs/native-adaptive-comparison.json"))
meta <- fromJSON(file.path(dest,"input.json"))
X <- matrix(readBin(file.path(dest,"X.bin"),"double",n=meta$n*meta$p),nrow=meta$n)
y <- readBin(file.path(dest,"y.bin"),"double",n=meta$n)
cpu <- function() sum(proc.time()[c("user.self","sys.self")])
# Small warm-up, excluded from all measurements.
invisible(ncvxHuberReg(matrix(seq_len(20)/20,nrow=10),seq_len(10)/10,
                       lambda=0.1,tau=1,penalty="Lasso",intercept=FALSE))
D <- X + 0
start <- cpu(); wall <- proc.time()[["elapsed"]]
selected <- cvNcvxHuberReg(D,y,penalty=cfg$native_penalty,
    nlambda=cfg$native_penalty_points,ntau=cfg$native_threshold_points,
    nfolds=cfg$folds,intercept=cfg$intercept,phi0=cfg$phi0,gamma=cfg$gamma,
    epsilon_c=cfg$native_cv_tolerance,epsilon_t=cfg$native_cv_tolerance,
    iteMax=cfg$native_cv_max_iterations)
selection_cpu <- cpu()-start; selection_wall <- proc.time()[["elapsed"]]-wall
fit_cpu <- fit_wall <- numeric(cfg$timing_repeats)
for (i in seq_len(cfg$timing_repeats)) {
    D <- X + 0
    start <- cpu(); wall <- proc.time()[["elapsed"]]
    result <- ncvxHuberReg(D,y,lambda=selected$lambdaMin,tau=selected$tauMin,
        penalty=cfg$native_penalty,intercept=cfg$intercept,phi0=cfg$phi0,gamma=cfg$gamma,
        epsilon_c=cfg$native_fit_tolerance,epsilon_t=cfg$native_fit_tolerance,
        iteMax=cfg$native_fit_max_iterations)
    fit_cpu[i] <- cpu()-start;fit_wall[i] <- proc.time()[["elapsed"]]-wall
}
# Match native contiguous-fold boundaries exactly, including the larger last fold.
size <- meta$n %/% cfg$folds
folds <- pmin((seq_len(meta$n)-1L)%/%size+1L,cfg$folds)
output <- list(configuration=cfg,package_version=as.character(packageVersion("ILAMM")),
    beta=as.numeric(result$beta),cv_beta=as.numeric(selected$beta),
    penalty=selected$lambdaMin,threshold=selected$tauMin,
    penalty_grid=as.numeric(selected$lambdaSeq),threshold_grid=as.numeric(selected$tauSeq),
    native_cv_scores=selected$mse,fold_id=folds,
    cv_including_refit_cpu_seconds=selection_cpu,cv_including_refit_wall_seconds=selection_wall,
    final_fit_cpu_seconds=fit_cpu,final_fit_wall_seconds=fit_wall,
    runtime=R.version.string,session_info=capture.output(sessionInfo()))
write_json(output,file.path(dest,"native.json"),pretty=TRUE,auto_unbox=TRUE,digits=17)
