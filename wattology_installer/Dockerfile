ARG BUILD_FROM
FROM $BUILD_FROM

COPY payload/wattology /opt/wattology
COPY run.sh /run.sh
RUN chmod a+x /run.sh

CMD [ "/run.sh" ]
