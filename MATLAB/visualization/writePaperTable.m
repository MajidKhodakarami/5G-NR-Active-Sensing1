% Format the publication summary as a LaTeX table.
% The reporting script writes this alongside CSV and MAT results.
function writePaperTable(S,path)
    fid=fopen(path,'w'); assert(fid>=0,'Cannot open LaTeX table');   % Open the file using the requested access and byte order.
    cleanup=onCleanup(@()fclose(fid));                               % Keep files closed when the cleanup object is released.
    lines={'\begin{table}[t]','\centering'};
    if all(S.KnownTruth)
        caption='Mean target-wise simulation metrics (dB averages).';
    else
        caption='Simulation metrics at the common evaluation anchor.';
    end
    lines{end+1}=['\caption{' caption '}'];
    lines{end+1}='\label{tab:simulation_metrics}';
    lines{end+1}='\footnotesize';
    lines{end+1}=['\begin{tabular}{@{}l' repmat('r',1,height(S)) '@{}}'];
    lines{end+1}='\toprule';
    headers=arrayfun(@(k) sprintf('D-CLEAN (%d)',k),S.MaxIterationsPerRange(:).','UniformOutput',false);     % Generate a method heading for each CLEAN budget; FFT uses zero iterations.
    headers(S.MaxIterationsPerRange==0)={'FFT'};
    lines{end+1}=['Metric & ' strjoin(headers,' & ') ' \\'];
    lines{end+1}='\midrule';
    labels={'PNFR (dB)','Doppler PSLR (dB)','Doppler ISLR (dB)', ...
        'Range PSLR (dB)','Range ISLR (dB)','Worst Doppler PSLR (dB)','Processing time (ms)'};
    fields={'PNFR_dB','DopplerPSLR_dB','DopplerISLR_dB','RangePSLR_dB','RangeISLR_dB','WorstDopplerPSLR_dB','Time_ms'};
    if all(S.KnownTruth)
        labels=[labels {'Range RMSE (m)','Doppler RMSE (Hz)'}];
        fields=[fields {'RangeRMSE_m','DopplerRMSE_Hz'}];
    end
    for j=1:numel(fields)
        values=S.(fields{j}); cells=cell(1,numel(values));           % Use a dynamic table field name to retrieve the metric values.
        for k=1:numel(values)
            if isfinite(values(k)),cells{k}=sprintf('%.2f',values(k));else,cells{k}='--';end
        end
        lines{end+1}=[labels{j} ' & ' strjoin(cells,' & ') ' \\'];   % Append a LaTeX row using the label and formatted method values.
    end
    lines=[lines {'\bottomrule','\end{tabular}','\end{table}'}];
    for j=1:numel(lines),fprintf(fid,'%s\n',lines{j});end
end
