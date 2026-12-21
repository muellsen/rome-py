# Native fixed-parameter timings, with archived native CV selection.
args <- commandArgs(trailingOnly=TRUE)
root <- normalizePath(args[1]); dest <- normalizePath(args[2])
.libPaths(c(file.path(root,"analysis/outputs/r-library-ilamm"), .libPaths()))
suppressPackageStartupMessages(library(ILAMM))
suppressPackageStartupMessages(library(jsonlite))
cfg <- fromJSON(file.path(root,"analysis/configs/native-adaptive-comparison.json"))
meta <- fromJSON(file.path(dest,"input.json"))
native <- fromJSON(file.path(dest,"native-archived.json"))
X <- matrix(readBin(file.path(dest,"X.bin"),"double",n=meta$n*meta$p),nrow=meta$n)
y <- readBin(file.path(dest,"y.bin"),"double",n=meta$n)
cpu <- function() sum(proc.time()[c("user.self","sys.self")])
invisible(ncvxHuberReg(X+0,y,lambda=native$penalty,tau=native$threshold,
    penalty=cfg$native_penalty,intercept=cfg$intercept,phi0=cfg$phi0,gamma=cfg$gamma,
    epsilon_c=cfg$native_fit_tolerance,epsilon_t=cfg$native_fit_tolerance,
    iteMax=cfg$native_fit_max_iterations))
for (i in seq_len(cfg$timing_repeats)) {
    D <- X+0
    start <- cpu();wall <- proc.time()[["elapsed"]]
    result <- ncvxHuberReg(D,y,lambda=native$penalty,tau=native$threshold,
        penalty=cfg$native_penalty,intercept=cfg$intercept,phi0=cfg$phi0,gamma=cfg$gamma,
        epsilon_c=cfg$native_fit_tolerance,epsilon_t=cfg$native_fit_tolerance,
        iteMax=cfg$native_fit_max_iterations)
    native$final_fit_cpu_seconds[i] <- cpu()-start
    native$final_fit_wall_seconds[i] <- proc.time()[["elapsed"]]-wall
}
stopifnot(max(abs(as.numeric(result$beta)-native$beta)) <= cfg$coefficient_kkt_tolerance)
native$beta <- as.numeric(result$beta)
native$selection_timing_source <- "Verified archived native CV, not rerun"
native$final_fit_timing_source <- "Fresh fixed-parameter native refits"
native$session_info <- capture.output(sessionInfo())
write_json(native,file.path(dest,"native.json"),pretty=TRUE,auto_unbox=TRUE,digits=17)
